---
title: 后训练经验
date: 2026-12-15
category: LLM
tags: [后训练, GRPO, 蒸馏, OOD, GQA]
---

### 工业界大模型后训练算法工程师是否在“刷单项分数”？除 GRPO 外还有哪些主流方法？
- **要点**：
  - **工作本质**：短期按能力条线（指令遵循、推理、代码/Agent、多模态、安全等）拉升核心指标，但不是纯刷榜，与刷分有 4 个本质区别：
    1. **防能力回退（Alignment Tax）**：用多任务混合训练 + 回归评测矩阵守住通用能力底线。
    2. **反 Reward Hacking**：识别并堵住模型钻规则空子（如极短敷衍回答）。
    3. **70% 精力在数据与奖励工程**：Error Analysis → 脏数据/难度过滤 → 合成长尾难例 → 设计更准的 Verifier/Rubric。
    4. **工程稳定性与线上闭环**：大规模分布式吞吐、训推一致性（`train_rollout_logprob_abs_diff`）、人工盲测 Win-rate。
  - **除 GRPO 外的主流后训练方法**：
    - **SFT / 拒绝采样微调（RFT）**：小模型冷启动必备，用 Verifier 筛出全对样本做 SFT；实现简单、稳定，能灌入 RL 靠试错撞不出的新能力。
    - **在线策略蒸馏（On-Policy Distillation，如 GKD）**：学生自己 rollout，强教师对每个 token 给稠密分布指导，抗分布偏移、小模型样本效率极高。
    - **离线/迭代偏好优化（DPO / SimPO / ORPO / KTO / Iterative DPO）**：无在线 RL 引擎开销，适合算力受限或主观风格对齐。
    - **在线 RL（GRPO 演进与 PPO）**：
      - **DAPO**：Clip-Higher（如 `eps_clip=0.2, eps_clip_high=0.28`）、Dynamic Sampling（过滤全 0/全 1 无效组）、Token-level Loss、超长软惩罚。
      - **Dr.GRPO**：去掉组内除以 `std` 和长度归一化偏差，缓解长度偏置。
      - **GSPO**：重要性采样比值从 token 级改为 sequence 级，在 MoE 与长推理上更稳。
      - **RLOO / REINFORCE++**：无 Critic、更简洁的 baseline 估计。
      - **PPO**：带独立 Critic 模型，多占显存，但适合主观 RM 打分和过程价值估计。
    - **混合奖励（Rule Verifier + LLM-as-a-Judge/Rubric）**：规则代码查硬约束 + 裁判模型查内容有用性，防敷衍偷懒。
- **例子**：
  - 在 `Qwen3.5-0.8B` 的 400 轮纯 GRPO 实验中，`eval 299` 的 IFBench 涨到 26.0%，但回复中位数掉到 **17 tokens**，这就是典型的无 KL / 纯硬规则下的长度塌缩与潜在 Reward Hacking 信号。
- **衔接点**：
  - 工业界做 0.8B–8B 小模型常用组合：**Error Analysis → 离线定向蒸馏 SFT 补短板 → DAPO/GRPO + 轻微 KL/混合奖励拉上限**。

### GRPO 是蒸馏吗？离线蒸馏 vs 在线蒸馏有何区别？0.8B 场景怎么选，什么是 OOD？
- **要点**：
  - **GRPO 不是蒸馏**：纯 RLVR 全程只有学生模型自己生成 + 规则 Verifier 打标量分，没有更强的教师模型参与。
  - **离线蒸馏（Offline / Off-Policy Distillation）**：
    - 做法：教师模型提前把训练集跑完生成回答（常配合 Verifier 过滤只留全对的），学生离线做 SFT。
    - 优缺点：工程极简、训练极快、适合冷启动灌入学生完全不会的能力；缺点是有**分布偏移（Exposure Bias）**——训练时看的是老师完美前缀，测试时要顺着自己可能写歪的前缀续写。
  - **在线蒸馏（Online / On-Policy Distillation，如 GKD）**：
    - 做法：学生自己在线 rollout 生成回答，再送给在线教师模型算学生走过的**每个 token 位置**的概率分布 $P_{\text{teacher}}$，用逐 token KL 拉近分布。
    - 优缺点：无分布偏移、监督信号极稠密（每个 token 都有指导，而 GRPO 整段只有 1 个标量分）；缺点是训练全程需额外 GPU 常驻教师模型。
  - **0.8B + 4 × 4090 D 场景的最优路线**：
    - 先做 Error Analysis 找失分约束与极短回复原因 → 用强模型做 **5,000–10,000 条薄弱难例的离线定向蒸馏 SFT**（补齐纯 RL 撞不出的能力、拉回正常长度）→ 再接 **改进版 GRPO/DAPO**（加 Dynamic Sampling + 轻微 KL `0.001` + 精选子集多 epoch + `num_steps_per_rollout=2`）。
  - **OOD（Out-Of-Distribution，分布外）**：
    - 测试集包含训练集从未见过的新题型/新分布（反义词 ID / 分布内）。
- **例子**：
  - 训练集 `IF_multi_constraints_upto5` 里的 `raw_reward` 从 0.37 涨到 0.64 是 **ID（分布内）得分**；独立测试集 `IFBench` 包含训练集没见过的全新约束规则，其得分从 16.33% 涨到 26.00% 测的是 **OOD 泛化能力**。

### GQA 为什么在 `num_query_groups=2` 时不能设 `TP=4`？模拟数据完整推演 GQA 计算过程
- **要点**：
  - **TP 与 GQA 的整除约束**：张量并行（TP）在 Attention 层按“头（Head）”均匀切分 Q、K、V 权重到各张卡上独立计算再 AllReduce，要求 `num_attention_heads % TP == 0` 且 `num_query_groups % TP == 0`。
    - 当 `n_q=8, n_kv=2` 时：`TP=2` 每卡分 `4Q + 1KV` 刚好整除；`TP=4` 时 `2 ÷ 4 = 0.5` 个 KV 头无法均分（Megatron 直接报错；推理框架即使复制 KV 头也会浪费一半 KV Cache 且增加跨卡 AllReduce 延迟）。
  - **GQA 核心思想**：介于 MHA（`n_kv == n_q`）与 MQA（`n_kv == 1`）之间，将 Q 头分成 `n_kv` 组，每组 `n_q / n_kv` 个 Q 头共享 1 组 K/V 头，大幅压缩 KV Cache 显存且几乎不损精度。
- **例子**：
  - 模拟设定：`B=1, L=4, D=1024, d_h=128, n_q=8, n_kv=2`（每 4 个 Q 头共享 1 组 K/V）：
    1. **输入**：`X` 形状 `[1, 4, 1024]`。
    2. **线性投影（省显存核心）**：`Q: [1, 4, 1024]`（8 头），`K, V: [1, 4, 256]`（仅 2 头，KV Cache 直接省 75%）。
    3. **切分多头**：`Q: [1, 8, 4, 128]`（`Q0~Q7`），`K, V: [1, 2, 4, 128]`（`K0/K1, V0/V1`），并在此步对 Q/K 加 RoPE。
    4. **分组共享**：`Q0~Q3` 共享 `K0, V0`；`Q4~Q7` 共享 `K1, V1`。扩展 `K, V` 为 `[1, 8, 4, 128]`（FlashAttention 内核可直接按 `q_head // 4` 索引，免复制）。
    5. **缩放点积注意力**：`Scores = Q @ K_exp^T / sqrt(128)` → `[1, 8, 4, 4]` → 加 Causal Mask + Softmax → 乘 `V_exp` 得 `[1, 8, 4, 128]`（同组不同 Q 头因自身向量不同，注意力权重仍各自独立）。
    6. **拼接 + 输出投影**：拼回 `[1, 4, 1024]`，乘 `W_O` 输出 `[1, 4, 1024]`。
  - **核心 PyTorch 手撕代码**：
    ```python
    # q: [B, n_q, L, d_h], k/v: [B, n_kv, L, d_h]
    groups = n_q // n_kv
    k_exp = k.repeat_interleave(groups, dim=1)  # [B, n_q, L, d_h]
    v_exp = v.repeat_interleave(groups, dim=1)  # [B, n_q, L, d_h]

    scores = torch.matmul(q, k_exp.transpose(-2, -1)) / (d_h ** 0.5)
    causal_mask = torch.triu(torch.ones(L, L, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)

    out = torch.matmul(weights, v_exp)
    out = out.transpose(1, 2).contiguous().view(B, L, n_q * d_h)
    ```
