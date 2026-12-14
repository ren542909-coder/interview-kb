---
title: GRPO 显存排障与 FlashAttention 原理
date: 2026-12-14
category: LLM
tags: [GRPO, 显存优化, FlashAttention, Recompute, 后训练面试]
---

### Q1：0.8B 小模型权重仅 1.6 GB，为什么在 48 GB 4090 D 上 OOM？完整排查与实现过程是什么？
- **要点**：
  - 静态显存（权重 + 梯度 + fp32 Adam 状态 ≈ 13 GB）并不大，真正撑爆显存的是**三个问题接连暴露并叠加**：
    1. **硬件后端受限 → 回退 `unfused attention`（$O(L^2)$ 激活）**：
       - 现象：原脚本写死 `--attention-backend flash`，在 RTX 4090 D（Ada `sm_89`）上直接报错 `No dot product attention backend is available`。
       - 根因：Qwen3.5-0.8B 的 `head_dim=256`，而 `sm_89` 单 SM 共享内存较小，FlashAttention-2（限制 `sm_89` 仅支持 `head_dim ≤ 192`）和 cuDNN FusedAttention（packed `thd` 下）均不支持其反向传播。
       - 改法：改为 `--attention-backend auto`，自动回退到 `UnfusedDotProductAttention`（Qwen3.5 共 24 层，其中 18 层是 GDN/FLA 线性注意力，只有 6 层是 full attention，回退仅影响这 6 层，但会把这 6 层的注意力矩阵从 $O(L)$ 变成 $O(L^2)$）。
    2. **大词表 `log_probs` 临时张量 + `unfused` 激活叠加 OOM（42.6 GiB）**：
       - 现象：切到 `auto` 后，在 `ppo_utils.py` 算 `log_probs` 时 OOM（试图分配 3.79 GiB）。
       - 根因：Qwen3.5 词表 $V = 248,320$，单卡 `max_tokens_per_gpu = 4096` 时单个 `fp32` logits 张量就占 `4096 × 248,320 × 4B ≈ 3.79 GiB`，加上 `masked_fill` / softmax 中间副本瞬间十几 GB，再叠加上一步的 $O(L^2)$ 激活就爆了 48 GB。
       - 演进过程：
         - **第 1 步尝试**：加 `--recompute-granularity selective --log-probs-chunk-size 1024`。`rbs=32, cg=16` 的 4 轮跑通了，但换到 `cg=64` 遇到更长 microbatch 时，GPU 3 在 45 GiB 处仍差 910 MiB 触发 OOM（说明 `selective` 显存余量太紧）。
         - **第 2 步加固**：升级为全层重算 **`--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`** + **`--log-probs-chunk-size 1024`**，彻底拉开显存余量，4 轮零 OOM 跑通。
    3. **正式训练第 26 轮长尾脏数据绕过 Dynamic Batching（单次申请 11.89 GiB）**：
       - 现象：正式训练跑得很稳（34–38s/轮），但在第 26 轮 `get_full_mask` 突然试图分配 11.89 GiB 炸卡。
       - 根因：`--use-dynamic-batch-size --max-tokens-per-gpu 4096` 只能在**样本之间**切 microbatch，**无法把单条超长样本切碎**。抽查 `train.jsonl` 分位数发现：p50 仅 637 字符，p95 仅 2,099 字符，p99 仅 6,614 字符（~1,800 tokens），但混有不到 1% 的极端长文档（max 高达 391,781 字符 ≈ 10 万 tokens）。第 26 轮抽中数万 token 样本，在 `unfused attention` 下单一个 $L \times L$ mask 就爆出 11.89 GiB。
       - 最终修复：加上 **`--rollout-max-prompt-len 2048`**，保留 ~99% 正常数据且严格保证单条 `prompt + response ≤ 4096`，400 轮正式训练全程零 OOM 跑完。
- **例子（核心重算参数的实际实现机制）**：
  - **`--recompute-granularity`（重算粒度）**：
    - `selective`：前向只丢弃显存占比大、计算占比小的局部算子（主要是 `core_attn` 注意力激活），反向时重算该部分；速度最快（单轮训练 ~6–8s），但本例中显存贴近 48 GB 红线。
    - `full`：前向把**整层 Transformer layer** 的中间激活都丢弃，只保留层输入，反向时重算整层前向；单轮训练多 ~3–4s（~10–12s），但激活显存降到最低。
  - **`--recompute-method`（重算分组方式，配合 `full` 使用）**：
    - `uniform`（均匀分组）：把全部 24 层均匀切分成若干个长度为 `recompute_num_layers` 的连续块，**所有层都参与重算**（最省显存）。
    - `block`（按块只重算前几层）：只对前 `recompute_num_layers` 层做重算，后面的层照常存激活（省显存不如 `uniform` 彻底）。
  - **`--recompute-num-layers 1`（每组重算层数）**：
    - 配合 `uniform` 表示**每 1 层单独作为一个 checkpoint 块**，反向传播时逐层重算、算完一层立刻释放该层激活，把峰值激活显存压到最小。

### Q2：后训练算法工程师面试时，针对这段排障和 GRPO 项目会被问什么？
- **要点**：
  - **对显存排障（算法岗重点看“是否影响效果与数据分布”，不死抠底层 CUDA）**：
    1. 遇到 OOM 为什么不直接调小 `global_batch_size` 或缩短 `max_response_len`？——优先用**数学完全等价**的工程手段（`recompute`、`log-probs-chunk-size`）保住算法超参，不靠妥协效果换显存。
    2. 用 `--rollout-max-prompt-len 2048` 过滤会不会引入数据偏差？——过滤前先统计分位数，确认只剔除 ~1% 极端长文档脏数据，覆盖评测集分布、未误杀核心任务。
    3. 把 `rollout_batch_size` 从 32 提到 64（`gbs` 128→256）对 GRPO 有什么影响？——大 batch 降低策略梯度方差、吞吐提速 ~1.9×，权衡是同数据量下参数更新步数减半。
  - **顺势深挖的后训练核心算法题**：
    1. 训练用 `k/n`（ratio）而评测用严格 `0/1`（strict）的原因（防 0.8B 初期全错导致 `zero_std` 学不动，同时警惕模型只挑简单约束刷分）。
    2. 回复中位数从 307 tokens 降至 17–21 tokens：需抽样检查是变精炼还是 length hacking，以及通用能力是否退化。
    3. `kl_coef=0` 下训练集 `raw_reward` 涨至 0.64、OOD IFBench 在 step 100→200 回落波动：讨论加入小 KL 系数或混入通用指令数据防过拟合。
    4. 关掉 `<think>`（`enable_thinking=False`）：减少 0.8B 长思考截断与格式破坏。

### Q3：`global_batch_size`、`max_response_len`、`recompute`、`--log-probs-chunk-size` 分别是什么？（含长文本约束与分块原理）
- **要点**：
  - **算法超参（改了会影响模型学出来的效果）**：
    - `global_batch_size`（256 = 64 题 × 4 采样）：每次参数更新看的样本总量，调太小会增大 GRPO 梯度方差。
    - `max_response_len`（2048）：每题最大生成 token 数。**为什么砍短学不会长文本约束？** 物理上写不完就被截断，组内 4 个回答全错（`zero_std`）导致 GRPO advantage 全为 0、无正梯度；**改成 2048 只是“必要条件”而非“充分条件”**，还取决于基座能否采出正样本、每题采样数 `n_samples`、Reward 是否防 length hacking 等。
  - **纯工程省显存参数（数学完全等价，不影响效果）**：
    - `recompute`：用“多算一遍前向”换“省掉中间激活显存”，梯度数值一模一样。
    - `--log-probs-chunk-size`（1024）：GRPO 需对每个生成 token 在全词表（248,320 词）做 `softmax` 求 `log_prob`，但每个 token 的计算互相独立，最终只需留 1 个标量。分块后每算完 1,024 个 token 就立刻释放草稿显存，4 批拼起来与一次性算结果一模一样，峰值显存降为 1/4。
- **例子**：
  - **长文本截断**：题目要求“写至少 800 词（~1,100 tokens），末句为 `In conclusion.`”，若 `max_response_len=512`，4 次采样全在 512 处截断拿 0 分，GRPO 组内无差异、梯度为 0。
  - **分块算 `log_probs`（桌子与草稿纸类比）**：4,096 个 token = 4,096 张 248,320 列的草稿纸，一次铺满桌子（显存）会 OOM；设 `1024` 后分 4 次铺，每次算出 1,024 个最终数字抄下来就扔掉草稿纸，桌子只需 1/4 大小。

### Q4：`--log-probs-chunk-size` 和 FlashAttention 是两个维度的优化吗？
- **要点**：
  - **是的，位置和维度不同，但核心思想都是“分块算、不把巨型中间表整张存进显存”**：
    - **FlashAttention（或 `recompute`）**：发生在 Transformer **中间层**，压的是 **序列长度 × 序列长度（$L \times L$）** 注意力表（长文本时最易炸）。
    - **`--log-probs-chunk-size`**：发生在 **输出头之后**，压的是 **Token 数 × 词表大小（$T \times V$）** 词表打分表（大词表时最易炸）。
  - 两者各管一摊、互不替代，大词表 + 长文本 RL 训练需同时解决。

### Q5：FlashAttention 要解决什么问题？是如何解决的？（含手算例子与 Safe Softmax）
- **要点**：
  - **解决的 2 个痛点**：① 标准 Attention 生成 $L \times L$ 大表导致显存 $O(L^2)$ 爆炸；② 速度瓶颈在 **HBM（慢主显存）反复读写搬运**，算力单元大部分时间在干等数据。
  - **3 个核心招式**：
    1. **Tiling（分块融合）**：把 $Q, K, V$ 切小块搬进超快的片上 **SRAM**，在里面一口气算完 `QK^T → softmax → 乘 V`，全程不把 $L \times L$ 写回 HBM，显存降为 $O(L)$。
    2. **Online Softmax（在线修正）**：分块时一开始不知道全局最大值，每读入新块发现更大值 $m_{\text{新}}$ 时，不用回头重读旧块，只需把之前累加的分子、分母整体乘上缩放因子 $e^{m_{\text{旧}} - m_{\text{新}}}$ 即可无缝统一基准，数学与标准 Softmax **完全精确等价**。
    3. **反向 Recompute**：前向只存极小的 $O(L)$ 统计量 $(m, l)$，反向时在 SRAM 里当场重算小块注意力，省掉海量 HBM 读写，反而比标准 Attention 更快更省显存。
  - **为什么公式里每个指数都要减最大值（Safe Softmax）？**
    - 分子分母同除 $e^m$ 数学结果完全不变；但工程上直接算 $e^{100}$ 会超出 `fp16/bf16` 上限变 `inf` 导致 `NaN`，减最大值后所有指数 $\le 0$，结果全落在 `(0, 1]` 之间绝不溢出。
- **例子**：
  - 1 个 Query 对 4 个 Key/Value，打分 `[2, 4, 1, 6]`，Value `[10, 20, 30, 40]`，标准 Attention（Safe Softmax，最大值 `6`）为：
    $$O = \frac{e^{2-6}\cdot 10 + e^{4-6}\cdot 20 + e^{1-6}\cdot 30 + e^{6-6}\cdot 40}{e^{2-6} + e^{4-6} + e^{1-6} + e^{6-6}} = \frac{e^{-4}\cdot 10 + e^{-2}\cdot 20 + e^{-5}\cdot 30 + e^{0}\cdot 40}{e^{-4} + e^{-2} + e^{-5} + e^{0}}$$
  - FlashAttention 每次只看 2 个数：
    1. **第 1 块 `[2, 4]` / `[10, 20]`**：暂定最大值 $m_1=4$，算得 $N_1 = e^{-2}\cdot 10 + e^{0}\cdot 20$、$l_1 = e^{-2} + e^{0}$，扔掉 `[2, 4]` 只留 $(4, l_1, N_1)$。
    2. **第 2 块 `[1, 6]` / `[30, 40]`**：发现新最大值 $m_2=6$，将旧的 $N_1, l_1$ 同乘 $e^{4-6}=e^{-2}$ 修正基准（直接变成 $e^{-4}\cdot 10 + e^{-2}\cdot 20$ 和 $e^{-4}+e^{-2}$），再直接加上第 2 块按基准 6 算出的分子分母，最后相除与标准结果完全一致。
- **衔接点**：
  - 正因为 FlashAttention 需把小块 $Q, K, V$ 和反向梯度同时塞进极小的片上 SRAM，4090 D（`sm_89`）SRAM 较小、塞不下 `head_dim=256` 的反向传播，才触发了 Q1 中被迫回退 `unfused attention` 的报错。
