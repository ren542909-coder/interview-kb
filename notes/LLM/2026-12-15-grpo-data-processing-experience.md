---
title: grpo训练过程中数据处理经验
date: 2026-12-15
category: LLM
tags: [GRPO, Reward Hacking, 数据清洗, KL惩罚, 指令遵循]
---

### 1. `any_zero_std` 飙到 84.4% 是什么意思？
- **要点**：
  - GRPO 靠“组内比高低”产生学习信号：每道题采样 $n=4$ 个回答，按组内标准化计算优势值 $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$。
  - **`zero_std`（零标准差）**：同一道题的 4 个回答拿了完全一样的分数（全 `0.0`、全 `1.0`，或全 `0.5` / `0.67`）。此时 $\text{std}(r)=0$ 且 $r_i - \text{mean}(r)=0$，4 条样本的 advantage 和策略梯度全为 0，模型从这道题上学不到任何东西。
  - **`any_zero_std`**：日志中所有分数档位的零方差组总占比。飙到 **84.4%** 意味着每轮 64 组里平均有 54 组（超 8 成算力）照常做了 rollout 和前向/反向传播，却产生零梯度，真正推动学习的只剩约 10 组。
  - **根本诱因**：模型发生极短回复坍缩、熵下降，同一道题采样 4 次几乎都吐出类似极短模板并稳定拿相同分数，组内失去“好回答 vs 差回答”的区分度。
- **例子**：
  - 在 Qwen3.5-0.8B 的 400 轮 GRPO 实验中，`any_zero_std` 从 Step 0–49 的 `48.1%` 一路升至 Step 300–399 的 `84.4%`（400 轮总计 `18,862 / 25,600 = 73.7%` 组无效），直接对应 IFBench 在 Step 250–400 停滞于 26.0% 不再上涨。
- **衔接点**：
  - 解决零方差空转需双管齐下：先靠 **KL 惩罚 + 数据清洗** 防止策略过早坍缩成单一短模板；必要时再叠加 slime 的 `--dynamic-sampling-filter` 丢弃 `std == 0` 的无效组。

### 2. 用 KL 惩罚 + 数据清洗具体如何做？
- **要点**：
  - **第一步：离线数据清洗（生成 `train_curated.jsonl`，不改原数据）**
    1. **筛约束数量**：只保留 1–2 条约束为主（最多混入 ≤15% 的 3 约束），剔除 4–5 约束——对齐 IFBench 100% 为 1–2 约束的分布，避免 0.8B 被过多冲突约束逼走极短捷径。
    2. **空壳探针过滤**：用极短假回复自动剔除纯负向作弊温床题（详见第 3 题）。
    3. **正向约束 2× 过采样 + 去超长脏样本**：强化需要充实内容与结构的题目，剔除 `>2048 tokens` 的脏长文档（详见第 4 题）。
  - **第二步：在 slime 中开启 KL 惩罚**
    - 将 `GRPO_ARGS` 从 `--kl-loss-coef 0` 改为 `--use-kl-loss --kl-loss-coef 0.02 --kl-loss-type low_var_kl`。
    - 在 `TRAIN_ARGS` 中显式指定 `--ref-load "$MODEL"`，把冻结的参考策略 $\pi_{\text{ref}}$ 锚定在原始官方 `Qwen3.5-0.8B` 上，防止策略偏离成无意义短词或乱码。
    - **开销与调参**：0.8B 权重仅约 1.6 GB，48 GB 显存无压力，每轮仅多 1 次 `ref_log_probs` 前向（约 +2–3s/轮）。`kl-loss-coef` 从 `0.02` 起步：若回复中位数仍快速跌破 80 tokens 则调大到 `0.04`；若训练 reward 涨不动则调小到 `0.01`。
  - **第三步：训练侧轻量极短护栏（仅 `split == "train"`，不影响 `eval` 官方口径）**
    - 当题目不含 `constrained_response` 或“极少字数上限”约束，但回复有效词数 `< 15`（或字符 `< 60`）时，将训练 reward 乘以 `0.1` 或置 `0.0`，从奖励侧彻底封死 `"none"` / `"1"` 拿高分。
- **例子**：
  ```bash
  # slime 启动脚本关键改动（scripts/run-qwen3.5-0.8B-if.sh）
  TRAIN_DATA=/root/autodl-tmp/datasets/if_train/train_curated.jsonl
  GRPO_ARGS=(
      --advantage-estimator grpo --kl-coef 0
      --use-kl-loss --kl-loss-coef 0.02 --kl-loss-type low_var_kl
      --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
  )
  TRAIN_ARGS=(... --ref-load "$MODEL" ...)
  ```
- **衔接点**：
  - 仅清洗数据而不加 KL 与极短护栏，0.8B 在纯规则 GRPO 下仍容易复发长度坍缩；监控指标时需同时盯紧 `eval/ifbench` 与 `eval/ifbench/response_len/median`（保持在 100–350 tokens 正常区间）。

### 3. 空壳探针过滤（用 `score_response()` 测 `["none", "nothing", "1", "ok", "yes"]`）是什么意思？需要模型推理吗？
- **要点**：
  - **完全不需要模型推理，也不需要 GPU**——它是纯 CPU 的 Python 字符串规则体检，扫完 9.5 万条数据仅需十几秒。
  - 现有的 `score_response(response, metadata)` 本质是纯规则校验器：直接拿写死的几个无意义极短词假装是模型回答送进去打分，如果连胡乱吐 `"none"` 都能拿到满分 `1.0`（更严格可设 `>= 0.5`），说明这道题全由负向/避错约束组成，是极短作弊温床，直接剔除（或最多随机保留 5%）。
  - **优势**：比人工枚举黑名单更精准，能自动区分同名约束的不同参数方向——例如 `keywords:letter_frequency` 的 `less than 12`（吐 `"none"` 拿 1.0 → 剔除）与 `at least 12`（吐 `"none"` 得 0.0 → 保留）。
- **例子**：
  ```python
  DUMMIES = ["none", "nothing", "1", "ok", "yes"]
  for row in train_jsonl:
      max_dummy = max(
          score_response(d, row["metadata"], train_reward_mode="ratio")
          for d in DUMMIES
      )
      if max_dummy >= 1.0:
          continue  # 作弊温床，剔除
      keep(row)
  ```
  - **会被剔除的坏题**：`Train Step 399` 数学建模题，约束为「不含词 `to`」+「字母 `e` 少于 12 次」。传入 `"none"` 后两条全过，直接得 `1.0` 满分 → 剔除。
  - **会被保留的好题**：约束为「至少写 3 个段落」或「包含 5 个以上不同数字」。传入 `"none"` / `"1"` / `"ok"` 全得 `0.0` 分 → 保留。

### 4. 正向约束 2× 过采样 + 去超长脏样本是什么意思？
- **要点**：
  - **正向约束 vs 负向约束**：
    - 负向/避错约束（如 `no_comma`、`forbidden_words`）：写得越短、越少越容易过；
    - 正向约束（如 `length_constraints:*`、`paragraphs:*`、`detectable_format:number_bullet_lists / multiple_sections / json_format / number_highlighted_sections`、`count:count_unique / counting_composition / count_increment_word`、`keywords:frequency`、`copy:*`）：必须实打实写出一定字数、段落、列表、JSON 或精确词频才能过，靠偷懒吐短词绝对过不了。
  - **2× 过采样（oversampling）**：离线构造 `train_curated.jsonl` 时，包含上述正向约束的样本写入 **2 份**（复制一份），其余普通样本写 **1 份**，最后整体随机打乱。这样训练时刷到充实内容/结构/计数题的概率翻倍，既对冲极短回复习惯，又针对性补齐 IFBench 失分最多的 `format`（75 错）和 `count`（46 错）短板。
  - **去超长脏样本**：原 `train.jsonl` 中混有约 1% 动辄数万字（最长 39 万字符）的极端长文档 prompt，离线清洗时直接滤除 `>2048 tokens` 的样本，从数据源头避免单条样本超长触发 `unfused` attention mask OOM。
- **例子**：
  - 第一次训练 Step 26 曾随机抽中一条数万 token 的脏长 prompt，导致 `unfused` attention 单次申请 `11.89 GiB` mask 显存直接 OOM；离线过滤 `>2048 tokens` 后既保持数据干净，又与 `--rollout-max-response-len 2048` 及 `--max-tokens-per-gpu 4096` 严格对齐。
