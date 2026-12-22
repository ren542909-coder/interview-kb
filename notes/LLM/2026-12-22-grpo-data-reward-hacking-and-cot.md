---
title: GRPO 数据工程、Reward Hacking、KL 惩罚与 CoT 实践
date: 2026-12-22
category: LLM
tags: [GRPO, Reward Hacking, 数据清洗, KL惩罚, 蒸馏, OOD, CoT, 指令遵循]
---

### Q1：工业界大模型后训练算法工程师是在“刷单项分数”吗？除 GRPO 外还有哪些主流方法？
- **要点**：
  - **工作本质（与刷榜的 4 个核心区别）**：① 防能力回退（Alignment Tax，靠多任务混合+回归评测矩阵守通用底线）；② 反 Reward Hacking（识别并堵住规则漏洞，如极短敷衍）；③ 70% 精力在数据与奖励工程（Error Analysis → 脏数据/难度过滤 → 难例合成 → 精准 Verifier/Rubric）；④ 工程稳定性与线上闭环（吞吐、`train_rollout_logprob_abs_diff`、人工盲测 Win-rate）。
  - **主流后训练方法谱系**：
    - **SFT / RFT（拒绝采样微调）**：小模型冷启动必备，用 Verifier 筛全对样本做 SFT，灌入纯 RL 靠试错撞不出的新能力；
    - **在线策略蒸馏（On-Policy Distillation，如 GKD）**：学生自己 rollout、强教师给逐 token 稠密分布指导，抗 Exposure Bias；
    - **离线/迭代偏好优化（DPO / SimPO / ORPO / KTO / Iterative DPO）**：无在线 RL 引擎开销，适合算力受限或主观风格对齐；
    - **在线 RL**：DAPO（Clip-Higher `0.2/0.28` + Dynamic Sampling + Token-level Loss + 超长软惩罚）、Dr.GRPO（去 `std` 与长度归一化偏置）、GSPO（序列级 IS，更稳于 MoE/长推理）、RLOO / REINFORCE++、PPO（独立 Critic，适合主观 RM 与过程价值）；
    - **混合奖励**：Rule Verifier（查硬约束）+ LLM-as-a-Judge / Rubric（查内容有用性，防敷衍偷懒）。
- **例子**：
  - Run 1（`Qwen3.5-0.8B` 400 轮纯 GRPO 无 KL）中，`eval 299` IFBench 表面涨到 `26.0%`（峰值 `26.33%`），但回复中位数崩到 **17 tokens**（55.7% 回答 `<20 tok`），属于典型的极短 Reward Hacking；工业界做 0.8B–8B 小模型常用 **Error Analysis → 定向蒸馏 SFT → DAPO/GRPO + 轻微 KL/混合奖励** 组合。

---

### Q2：GRPO 是蒸馏吗？离线蒸馏 vs 在线蒸馏有何区别？什么是 ID 与 OOD？
- **要点**：
  - **GRPO 不是蒸馏**：纯 RLVR 全程只有学生模型自己生成 + 规则 Verifier 打标量分，没有教师模型。
  - **离线蒸馏（Offline Distillation）**：教师提前生成样本（常配合 Verifier 过滤）→ 学生离线 SFT。工程极简、训练快、适合冷启动；缺点是存在**分布偏移（Exposure Bias）**——训练看老师完美前缀，推理要顺自己可能写歪的前缀续写。
  - **在线蒸馏（Online / On-Policy Distillation，如 GKD）**：学生自己在线 rollout → 在线教师对学生走过的每个 token 位置计算 $P_{\text{teacher}}$ 并做逐 token KL。无分布偏移、监督极稠密；缺点是全程需额外 GPU 常驻教师模型。
  - **0.8B + 4×4090 D 实用路线**：先 Error Analysis → 用强模型做 **5,000–10,000 条薄弱难例离线定向蒸馏 SFT** → 再接改进版 GRPO/DAPO（Dynamic Sampling + 轻微 KL `0.001` + 精选子集 + `num_steps_per_rollout=2`）。
  - **ID vs OOD**：ID（In-Distribution）是与训练集同分布指标；OOD（Out-Of-Distribution）测试训练集未见过的新规则/新分布。
- **例子**：
  - `IF_multi_constraints_upto5` 上 `raw_reward` 从 `0.37 → 0.64` 是 **ID 得分**；独立测试集 `IFBench`（58 种约束与训练集 54 种精确重合为 0）从 `17.00%`（或 `16.33%`）涨到 `26.00%` / Run 2 正常长度 `22.00%` 测的是 **OOD 泛化**。

---

### Q3：`any_zero_std` 飙到 84.4% 是什么意思？为什么 `max_response_len` 与奖励设计（`k/n` vs `0/1`）都会触发它？
- **要点**：
  - **`zero_std`（零标准差）**：同题采样 $n=4$ 条回答拿了完全相同分数（全 `0.0`、全 `1.0` 或全 `0.5/0.67`），此时 $\text{std}(r)=0$ 且 $r_i - \text{mean}(r)=0$，4 条样本梯度全 0，算力纯空转。
  - **常见三大诱因**：
    1. **极短坍缩与熵下降**：Run 1 后期模型吐雷同短模板拿稳定分数，`any_zero_std` 从 Step 0–49 的 **`48.1%`** 飙到 Step 300–399 的 **`84.4%`**（每轮 64 组中 54 组无效；400 轮总计 `18,862 / 25,600 = 73.7%` 无效），IFBench 在 Step 250–400 停滞。
    2. **奖励过稀疏（纯 `0/1` strict）**：0.8B 初期多约束全过概率极低、易全 0 死锁，故训练用 `k/n` ratio 提供稠密梯度、评测坚持官方 strict `0/1`（但需防模型只挑简单约束刷分）。
    3. **`max_response_len` 过短截断**：长文本约束物理上写不完，4 条全截断拿 0 分导致 `zero_std`；放宽到 `2048` 只是**必要条件**而非充分条件，还取决于基座采样能力、`n_samples` 与防作弊护栏。
- **例子**：
  - 题目要求“写至少 800 词（~1,100 tokens），末句为 `In conclusion.`”，若设 `max_response_len=512`，4 次采样全部截断拿 0 分，组内无差异、梯度恒为 0。

---

### Q4：如何用“数据清洗（空壳探针 + 正向过采样 + 去脏长）+ KL 惩罚 + 极短护栏”根治 Reward Hacking？
- **要点**：
  1. **离线数据清洗（生成 `train_curated.jsonl`，56,241 条，不改原数据）**：
     - **筛约束数量**：仅保留 1–2 约束为主（最多混入 `≤15%` 3 约束，剔除 4–5 约束），对齐 IFBench（85.3% 单约束 + 14.7% 双约束）分布；
     - **空壳探针过滤（纯 CPU，零模型推理，9.5 万条仅十几秒）**：用 `score_response()` 拿 `["none", "nothing", "1", "ok", "yes"]` 假装回答打分，凡 `max_dummy >= 1.0` 直接剔除（剔除 10,030 条纯负向/避错作弊温床题）。比人工黑名单精准，能自动区分同名约束方向——如 `letter_frequency less than 12`（吐 `"none"` 得 1.0 → 剔除）vs `at least 12`（得 0.0 → 保留）；
     - **正向约束 2× 过采样**：对 `length_constraints / paragraphs / format / count / keywords:frequency / copy` 等 20 种必须实打实写内容的约束写 2 份并打乱，对冲极短习惯并补齐 IFBench 失分大户（`format` 75 错、`count` 46 错）；
     - **去超长脏样本**：用 Qwen3.5 tokenizer 滤除 `>2048 tokens` 脏长文档（~1%，505 条，原数据 max 高达 391,781 字符 ≈ 10 万 tokens），根治 Step 26 `unfused` mask `11.89 GiB` OOM。
  2. **开启 KL 惩罚**：`--use-kl-loss --kl-loss-coef 0.02 --kl-loss-type low_var_kl --ref-load "$MODEL"`（0.8B 仅增 ~1.6 GB 显存、+2–3s/轮）。调参经验：若中位数仍跌破 80 tok 调大至 `0.04`；若后期 `kl_loss` 过高拉回偏强（Run 2 后期涨至 0.22–0.45 导致 200 步后微降）则下调至 `0.005–0.01`。
  3. **训练侧极短护栏（仅 `split == "train"`，不改 `eval` 官方口径）**：不含合法极短约束时，有效词数 `<15` 且字符 `<60` 乘以 `0.1` 惩罚因子，彻底封死 `"none"` / `"1"` 拿高分。
- **例子**：
  ```python
  DUMMIES = ["none", "nothing", "1", "ok", "yes"]
  for row in train_jsonl:
      if max(score_response(d, row["metadata"], train_reward_mode="ratio") for d in DUMMIES) >= 1.0:
          continue  # 如 Train Step 399 "不含 'to' + 'e'<12次" 吐 "none" 拿 1.0 -> 剔除
      keep(row)     # 如 "至少3段 / 含5个以上数字" 吐假词全 0.0 -> 保留
  ```
  - 落地效果（Run 2）：彻底根除极短作弊（回复中位数稳在 `334 tokens`），`≥20 tok` 正常通过率升至 **20.8% (58/279)** 三方最高；同时需盯紧正向过采样带来的截断率上升（Run 2 达 `33.3%`，后续拟回调过采样至 `1×–1.5×`）。

---

### Q5：多约束指令遵循 GRPO 中有无 CoT（`enable_thinking`）的影响与实测结论？纯评测需要 4 张卡吗？
- **要点**：
  - **无 CoT（`enable_thinking=False`）的瓶颈**：0.8B 只能单次前向“盲写”，硬算/规划类约束（`words:consonants` Run 2 15/15 错且 13 题撞 2048 截断、`count:word_count_range` 10/11 错）大面积卡在 `0%–9%`。
  - **开启 CoT（`enable_thinking=True`）的理论权衡与实际踩坑**：`<think>...</think>` 草稿纸理论上利于规划，但长思考会拉长到 1,000–3,000+ tok（单轮耗时约从 ~44s 增至 ~75–95s），且若未闭合 `</think>` 会直接判 0（需确保 `if_multi_constraint.py` 兼容 prompt 末尾已带 `<think>\n` 的剥离）。
  - **0.8B 实测摸底结论（2026-12-21，4096 预算）**：贪心（`T=0`）下 300/300 全截断（重复率 82%）；改官方推荐采样（`T=0.6, p=0.95, k=20`）后 `</think>` 闭合率仍仅 **`0.33%` (1/300)**（唯一闭合题思考 2,375 tok 后输出 `"I don't know"` 得 0 分，重复率 75.7%）。根因是 **0.8B 容量不足以支撑思考模式下的多轮自检收敛**，故 0.8B 放弃直接开 CoT 训 GRPO。
  - **纯评测卡数选择**：0.8B 权重仅 ~1.6 GB，即使 `max_response_len=4096` **单卡（24/48 GB）即可**（约 4–6 分钟，~￥0.2–0.3）；4 卡约 1.5–2.5 分钟（~￥0.4），已开 4 卡机时直接顺手跑最省事。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` GRPO 训练中遇到全组 reward 相同（`zero_std`）怎么定位和解决？**
   - **答题抓手**：先区分是“题太难全 0”还是“策略坍缩/题太水全 1”；像 Run 1 从 48.1% 飙到 84.4% 就是极短作弊+熵坍缩，靠空壳探针去作弊题 + 难度对齐（筛 1–2 约束）+ KL 约束 + DAPO Dynamic Sampling 组合治理。
2. **`[面经高频]` 在规则奖励或 RM 场景下，你遇到过什么 Reward Hacking？怎么发现、怎么防住又不误伤正常分布？**
   - **答题抓手**：直接讲 Run 1 实战：OOD 表面涨到 26.33% 但中位长度暴跌 `309 → 17 tok`、70% 通过题靠 `"1"` 混分；通过拆分 `≥20 tok` 正常通过率拆穿假涨分，用“数据侧空壳探针+正向过采样 + 算法侧 `low_var_kl` + 训练侧极短护栏（评测保持官方口径）”三管齐下，把正常通过率从 15.7% 提到 20.8%。
3. **`[延伸追问]` 为什么训练用 `k/n` ratio 奖励而评测用严格 `0/1`？这会不会引入训练-评测目标不一致（Train-Eval Gap）？**
   - **答题抓手**：会引入轻微 gap（模型可能偏向优先刷容易的子约束），但 0.8B 初期用纯 `0/1` 会导致严重全 0 `zero_std` 根本训不动；工程上可以先用 `k/n` 冷启动或只保留 1–2 约束减小 gap，后期再过渡到 strict 或给“全过”加 bonus。
4. **`[面经高频]` 为什么用 `--rollout-max-prompt-len 2048` 截断/过滤训练数据？怎么证明没引入严重数据偏差？**
   - **答题抓手**：先做全量分位数统计（p50=637、p95=2,099、p99=6,614 字符），证明剔除的只是 `<1%`（505/56k）极端数万字脏文档，且 100% 覆盖 IFBench 评测集长度分布，同时根除了 11.89 GiB mask OOM。
5. **`[延伸追问]` 离线蒸馏 vs 在线蒸馏（GKD）vs 纯 GRPO，在 0.8B/4B 小模型上怎么选型？**
   - **答题抓手**：纯 GRPO 只能“放大基座已有概率的正确路径”，撞不出的硬能力（如 0.8B 的精确音节/回文）学不动；小模型最划算的工业范式是先 Error Analysis 找盲区 → 离线定向蒸馏 SFT 灌能力 → 再接 GRPO/DAPO 拉泛化和抗 Exposure Bias；若算力允许放常驻教师卡，再考虑 GKD 在线蒸馏。
