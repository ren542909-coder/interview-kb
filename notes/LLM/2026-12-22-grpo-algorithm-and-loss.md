---
title: GRPO 核心原理：LogProbs、Importance Ratio、Clip 与 Batch 机制
date: 2026-12-22
category: LLM
tags: [GRPO, Importance Sampling, Clip-Higher, LogProbs, Policy Loss, Dynamic Batch]
---

### Q1：reward、advantage 和 token-level loss 分别是什么关系？GRPO loss 是不是把 logits 和 labels 相减？
- **要点**：
  - `reward` 评价整条回答，`advantage` 表示这条回答相对同组回答的好坏，`loss_mask` 决定哪些 token 参与训练。
  - **GRPO 不是 SFT 的交叉熵（logits 与人工 labels 相减）**：它没有人工标准答案 labels，response token ID 只是模型自己采样的动作，用来从 logits 取出对应动作的 `log_prob`。核心优化目标是 `policy_loss ≈ -ratio × advantage`（带 clip 与 `loss_mask`）：正 advantage 提高已采样 token 概率，负 advantage 压低概率。

---

### Q2：`rollout_log_probs`、`log_probs` 和 `old_log_probs` 有什么区别？两种情况下 policy loss 如何计算？
- **要点**：
  - `rollout_log_probs`：来自 **SGLang 采样阶段**，记录生成时每个 response token 的 log probability。
  - `log_probs`：来自 **Megatron 训练阶段**，将 `prompt + response` 做 Teacher Forcing 前向重新算出的当前 actor 对这些 token 的 log probability。
  - `old_log_probs`：不是 `Sample` 里固定存在的独立字段，而是 policy loss 选作分母的旧策略概率（注意区分 `ref_log_probs`，后者只服务于 reference KL）：
    - 开启 `--use-rollout-logprobs`：`old_log_probs = rollout_log_probs`（比较当前 Megatron actor 与 SGLang 采样策略，纳入训推数值差异）；
    - 关闭（默认）：`old_log_probs = batch["log_probs"]`（比较当前 Megatron actor 与更新前 Megatron actor；单步更新时直接复用 `log_probs.detach()`）。
  - 计算路径：`ratio = exp(current_log_prob - old_log_prob)`，与 advantage 结合后经 PPO/GRPO clip 得 policy loss。
- **例子**：
  - SGLang 保存 `rollout_log_probs = [-0.8, -1.2, -0.5]`；训练时 Megatron 重新计算当前 `log_probs`。
  - 旧概率 `0.50`（`-0.693`）、新概率 `0.60`（`-0.511`）时，`ratio = exp(-0.511 - (-0.693)) = 1.20`。
  - 当前 `4×4090 D` 同步 1 步更新实验中未开启 `--use-rollout-logprobs`，`train/ppo_kl = 0.0`、`train/pg_clipfrac = 0.0`；`rollout_log_probs` 仍自动用于监控训推对齐（Run 2 实测 `train_rollout_logprob_abs_diff ≈ 0.0189`，非常健康）。

---

### Q3：什么是异步 off-policy 滞后？同步 RL 为什么也要用 Importance Ratio + Clip？
- **要点**：
  - **On-policy**：用最新权重生成的样本立刻更新该权重。
  - **异步 off-policy 滞后（Staleness）**：为避免推理卡与训练卡互相干等，训练卡拿数据 A 把权重从 `v0 → v1` 时，推理卡继续用旧权重 `v0` 生成数据 B；等数据 B 交给训练卡时已是 `v1`，形成拿旧策略数据更新新策略的滞后（如 one-step off-policy）。
  - **同步 RL 仍用 importance ratio + clip 的 2 个原因**：
    1. **多 mini-batch / 多 epoch 更新**：同一批 rollout 样本拆成多个 mini-batch 连续更新权重，从第 2 步起权重已变，变成同步下的 off-policy；
    2. **Train-Inference Mismatch**：SGLang 与 Megatron 在算子/精度（如 FP8 推理 + BF16 训练，或 GDN/`unfused` 差异）下存在隐式轻微 off-policy。

---

### Q4：`rollout_batch_size`、`global_batch_size`、`micro_batch` 与 `num_microbatches` 的区别，以及为什么 `micro_batch` 和梯度累积绑定？
- **要点**：
  - `rollout_batch_size × n_samples_per_prompt` = 每轮总采样条数（如 `64 × 4 = 256`）。
  - `global_batch_size`（管优化）：每执行 **1 次 `optimizer.step()`** 消耗的总样本数；每轮参数更新次数 `num_steps_per_rollout = (rbs × n) / gbs`。
  - `micro_batch`（管显存）与梯度累积：单卡一次真正塞进显存做 `forward + backward` 的小批（静态按 `micro_batch_size`，动态按 `max_tokens_per_gpu`）。显存装不下整个 `global_batch` 时，必须拆成多个 `micro_batch` 依次前向反向、累加 `param.grad`（期间不改权重、算完即释放激活），最后统一 AllReduce + `optimizer.step()`。静态下满足：
    $$\text{global\_batch\_size} = \text{micro\_batch\_size} \times \text{DP 卡数} \times \text{梯度累积步数}$$
    不改变数学结果。
  - **为什么 slime 的 `num_microbatches` 是 `list[int]`**：动态打包下每次权重更新打包出的 micro batch 数量可能不同。`len(num_microbatches)` = 本轮做**几次权重更新**；`num_microbatches[i]` = 第 `i` 次更新前单卡连续跑几个 micro batch 累加梯度（如 `[20]` 表示 1 次更新、累加 20 个 micro batch，不是只有 1 个 micro batch）。
  - **为什么 `len(num_microbatches) == 1` 能跳过单独重算 `old_log_probs`，而 `len > 1` 不行**：
    - `len == 1`（如 `[20]`）：20 个 micro batch 前向时权重始终是 $\theta_0$，前向算出的 `new_log_probs` 与提前拿 $\theta_0$ 单独算的完全一致，直接 `log_probs.detach()` 复用即可（`can_reuse_log_probs_in_loss = True`）；
    - `len > 1`（如 `[10, 11]`）：第 1 次更新后权重已变为 $\theta_1$，第 2 次更新前向算的是 $\theta_1$ 概率，若未提前拿 $\theta_0$ 算好 `old_log_probs`（或开启 `--use-rollout-logprobs`），就再也拿不到 $\theta_0$ 的概率。
  - **多步 mini-batch 更新权衡**：拆成 2–4 步可在同等 rollout 成本下多走几步梯度下降、加快前期收敛；但拆太细会导致后几步大量 clip 浪费算力、重复训旧样本致 **entropy 过快坍塌**、单步梯度方差变大（`grad_norm` 抖动）。工程甜点区通常为 **1–4 步/轮**。
- **例子**：
  - 静态 4 卡 `DP=4`、一轮 256 条（每卡 64 条）：`gbs=256, micro_batch=4` → 每卡累 `16` 个 micro batch 更新 1 次。
  - slime 动态 `max_tokens_per_gpu=4096`：`gbs=256` → `num_microbatches=[20]`（`len==1`，可复用 `detach()`）；改为 `gbs=128` → `num_microbatches=[10, 11]`（`len==2`，必须预计算 `old_log_probs` 或开 `--use-rollout-logprobs`）。

---

### Q5：Importance Ratio 的无偏数学推导、Clip 锁死求导为 0 与 Clip-Higher（`1.2 → 1.28`）的原理？
- **要点**：
  - **Importance Ratio 无偏推导**：目标 $J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[A(y)]=\sum_y \pi_\theta(y)A(y)$ 不可枚举，用旧策略样本 $y_i\sim\pi_{\text{old}}$ 的样本均值 $\hat{\mu}_f=\frac{1}{N}\sum f(y_i)$ 估计，期望为 $\sum_y \pi_{\text{old}}(y)f(y)$。要使 $\mathbb{E}[\hat{\mu}_f]=J(\theta)$，唯一无偏解为 $f(y)=\frac{\pi_\theta(y)}{\pi_{\text{old}}(y)}A(y)=r(\theta)A(y)$（若直接令 $f=\pi_\theta A$ 会多乘 $\pi_{\text{old}}$ 而有偏）。
  - **梯度双重约分纠正滞后**：
    $$\mathbb{E}_{y\sim\pi_{\text{old}}}\Big[\frac{\pi_\theta(y)}{\pi_{\text{old}}(y)}A(y)\nabla_\theta\log\pi_\theta(y)\Big] = \sum_{y} \cancel{\pi_{\text{old}}(y)}\frac{\cancel{\pi_\theta(y)}}{\cancel{\pi_{\text{old}}(y)}}A(y)\frac{\nabla_\theta\pi_\theta(y)}{\cancel{\pi_\theta(y)}} = \nabla_\theta J(\theta)$$
    **Importance Ratio 纠偏（Bias），Clip 压方差爆炸（Variance）**。
  - **Clip 锁死求导为 0**：单 token 目标 $J(\theta)=\min\big(rA,\ \text{clip}(r, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})A\big)$。好词（$A>0$）涨超 $1+\epsilon_{\text{high}}$ 或差词（$A<0$）跌破 $1-\epsilon_{\text{low}}$ 时，$\min$ 选中常数项 $\text{const}\cdot A$，对 $\theta$ 求导严格为 **`0`**（踩刹车，防止把答错句子里的正常语法词压死到 0）。
  - **为什么对称裁剪 `1.2` 会导致熵坍塌，而 Clip-Higher（`1.2 → 1.28`）能缓解**：
    - 约束 $\pi_{\text{new}} \le 1.2 \cdot \pi_{\text{old}}$ 是乘法上限，高频词单次允许涨幅远大于低频词，迅速霸占概率和为 1 的空间，导致分布尖刺、熵崩与 `zero_std`。
    - 放宽上界到 `1.28` 时，由于任何词概率天花板都是 `1.0`，高频词原本就摸不到 `1.20`（吃不到红利），多出的 `0.08` 空间几乎全给了低频探索词（涨幅提速 40%）；下界仍守 `0.8` 防分布崩溃。
  - **RLVR 中 `kl_coef=0` 的两面性**：纯硬规则 Verifier 下常设 `kl_coef=0` 以省掉 Ref 模型显存/前向并允许大幅改写分布（靠小学习率 `1e-6` + OOD 评测兜底）；但在容易发生极短作弊的任务上（如 0.8B 多约束），完全 `kl=0` 易引发长度坍缩，仍需开启适度 `--use-kl-loss`（详见《GRPO 数据工程、Reward Hacking、KL 惩罚与 CoT 实践》）。
- **例子**：
  - **Clip 求导为 0**：$A=+2,\ \epsilon_{\text{high}}=0.28,\ r=1.5$ → $\min(3.0, 2.56)=2.56$（常数），$\partial(2.56)/\partial\theta = 0$。
  - **高频词 vs 低频词撞线与 Clip-Higher**：
    - 旧概率 `0.75` 的高频词：`0.75 → 0.85`（$r=1.13$）→ `0.92`（超 `0.90` 刹车，自由涨 `+0.15`）；旧概率 `0.85` 的高频词最大比值 $1.0/0.85 \approx 1.176 < 1.20$，放宽到 `1.28` 对它毫无加成；
    - 旧概率 `0.01` 的低频词：到 `0.012` 就撞 `1.2` 线，放宽到 `1.28` 后可多涨 40%（`0.012 → 0.0128`）；
    - 坏词（旧概率 `0.50`, $A=-1$）：`0.50 → 0.43` → `0.35`（$r=0.70 < 0.8$），$\min(-0.70, -0.80) = -0.80$ 选中常数刹车停跌。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` 手推 GRPO 目标函数，它和 PPO 的核心区别是什么？为什么能省掉 Critic？**
   - **答题抓手**：PPO 用 Critic 估计 $V(s)$ 做基线，显存多占一份模型+优化器；GRPO 对同 prompt 采样 $G$ 条回答用组内相对均值/标准差做 Advantage，省掉 Critic，但代价是同组全对/全错时 `std=0` 梯度消失，且序列级标量奖励广播到所有 token 导致信用分配偏粗。
2. **`[面经高频]` KL 散度加在 Reward 里（`kl_coef`）和加在 Loss 里（`kl_loss_coef`）有什么区别？GRPO 为什么常用 `low_var_kl`（k3 估计器）？**
   - **答题抓手**：加在 Reward 里会进 GAE/组内标准化直接重塑每步回报；加在 Loss 里作为显式正则项与策略梯度解耦，GRPO（DeepSeekMath/R1）默认加在 Loss 里并用非负低方差的 k3 估计器 $r - \log r - 1$（$r=\pi_{\text{ref}}/\pi_\theta$），避免 $\log\pi_\theta - \log\pi_{\text{ref}}$ 出现负值和高方差。
3. **`[延伸追问]` 在同步 1-step-per-rollout（`rbs×n == gbs`）的 GRPO 实验里，开启 `--use-rollout-logprobs` 或 `--use-tis` 有多大影响？怎么判断是否需要开？**
   - **答题抓手**：同步单步更新下 `can_reuse_log_probs_in_loss=True` 已跳过重复前向，开不开不提速；核心看训推对齐指标 `train_rollout_logprob_abs_diff`——在 4090 D 跑 Run 2 全程仅 `0.0189`（对应 `ratio ≈ 0.98–1.02`，远小于 `[0.8, 1.28]` 裁剪带），所以影响极小；只有多步 mini-batch、异步 rollout、FP8 推理或 MoE 训推误差飙升（如 `> 0.05`）时才需要开 `--use-tis` 或 `--use-rollout-logprobs` 纠偏。
4. **`[面经高频]` 什么是熵崩（Entropy Collapse）？怎么通过监控指标预警和缓解？**
   - **答题抓手**：策略分布过快变尖刺导致采样雷同、`any_zero_std` 飙升（Run 1 从 `48.1%` 升至 `84.4%`）；监控 `entropy_loss`、`any_zero_std`、`response_len/median`，用 Clip-Higher（`1.28`）、适度 KL、控制 `num_steps_per_rollout`（1–4）和 Dynamic Sampling 缓解。
