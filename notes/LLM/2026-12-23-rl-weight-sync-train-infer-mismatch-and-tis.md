---
title: RL 权重同步、训推不一致、TIS 推导与异步 PipelineRL
date: 2026-12-23
category: LLM
tags: [权重同步, Train-Infer Mismatch, TIS, PPO, GRPO, 异步RL, PipelineRL, slime]
---

### Q1：RL 权重同步机制（绝不走磁盘）的 4 个环节具体是什么意思？后训练算法岗需要掌握到什么程度？
- **要点**：
  - **为什么绝不走磁盘**：每 step 把几十 GB 权重写盘再让推理引擎重读，会把吞吐拖慢数倍并写爆 SSD，因此 RL 框架全走 **GPU 显存到显存的在线同步**。
  - **① 按层 / bucket 流式聚合与 Resharding**：
    - Megatron 与 SGLang 是两套独立框架，**权重命名**（如 Megatron 把 Q/K/V 融合成 `linear_qkv.weight`，SGLang 走 HF 命名 `q_proj/k_proj/v_proj`）和**并行切分（TP/PP）**均不一致，必须经转换器映射并重新分片（Resharding，见 `slime/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py`）；
    - **为什么按 bucket（小桶）流式传**：如果把整个模型一次性复制转换后再发，显存瞬间翻倍必 OOM；按几百 MB 一小桶流式处理（拼完一桶 → 覆盖 SGLang 对应层 → 立刻释放临时显存 → 下一桶），能把额外显存峰值压在几百 MB。
  - **② 显存直传的两种路径**：
    - **Colocate 同卡（4×4090 D 模式）**：同卡上的 Megatron 与 SGLang 是两个进程，通过 **CUDA IPC 句柄**（`/update_weights_from_tensor`，见 `update_weight_from_tensor.py`）相当于“发显存门牌号而不是搬家具”——只传几百字节句柄，SGLang 直接映射并在显卡内部高速拷贝（~1 TB/s，不经过 CPU/PCIe）；
    - **训推分离（跨卡 / 跨机）**：物理显存不在一起，不能用 CUDA IPC，需在训练主卡与所有推理卡之间建**专用 NCCL 通信组**（见 `update_weight_from_distributed.py`），按桶经 NVLink / RDMA 广播。
  - **③ 同步前暂停生成 + `flush_cache`**：
    - 暂停生成防止同一条回复前半段用旧权重、后半段用新权重；
    - `flush_cache` 清空 SGLang RadixAttention 缓存的**旧权重 K、V 向量**——权重更新后旧 K、V 已经作废，不清的话下一轮会拿“新权重的 Q”去配“旧权重的 KV”算 Attention，数学上完全错乱且不报错。
  - **④ 校验手段（防静默错位）**：
    - **日常指标 `train_rollout_logprob_abs_diff`**：对比 SGLang 采样 logprob 与 Megatron 重算 logprob 的平均绝对差；正常只剩算子浮点误差，稳在 `~0.01–0.02`，一旦漏同步某层或 QKV 切分错位会瞬间飙升至 `0.1+` 甚至 `1.0+`；
    - **调试开关 `--check-weight-update-equal`**：新模型适配期开启，同步后逐张量比对两边权重 100% 数值相等，正式长训关闭。
  - **后训练算法岗掌握边界**：不要求手写 CUDA IPC / NCCL 底层源码，但必须吃透**完整数据流、异常指标排障（区分正常算子差 vs 静默错位）以及系统-算法联动（Mismatch / TIS / 异步 RL）**。
- **例子**：
  - 4×4090 D 跑 `Qwen3.5-0.8B` 实测：CUDA IPC 同步仅 **`~0.47s`**；Run 2 400 步 `train_rollout_logprob_abs_diff` 均值/中位数均为 **`0.0189`**（每 50 步平稳在 `0.0181–0.0201`）。
- **衔接点**：
  - 承接 `系统与工程/2026-12-22-slime-distributed-and-memory-hierarchy.md`（`Q3`）的 Colocate 切换与存储清单。

---

### Q2：`rollout_log_probs` 和“更新前训练侧得到的 `old_log_probs`”到底有什么区别？同权重同句子为什么会不等？
- **要点**：
  - **直觉区分（它们来自“两个不同的人”）**：
    - **`rollout_log_probs`（`log π_rollout`）**：**真正掷骰子生成 token 的推理引擎（SGLang）**在自回归采样时眼里该 token 的概率；
    - **更新前训练侧 `old_log_probs`（`log π_train_old`）**：把 SGLang 已经写好的整句话喂给**训练引擎（Megatron）**，在参数还没更新时重新前向算出的概率。
  - **为什么同一套权重、同一句话，两个引擎算出来的概率依然不等？（4 个工程原因）**：
    1. **底层算子与 BF16 浮点累加顺序不同**：SGLang 走 FlashInfer / PagedAttention / CUDA Graph 逐 token 生成，Megatron 走 FlashAttention-2 或 4090 D 回退的 `unfused` attention 整句并行前向；BF16 浮点不满足结合律（`(a + b) + c ≠ a + (b + c)`），几十层累积下来就会产生系统偏移（Run 2 实测 `0.0189` 正源于此）；
    2. **MoE 路由翻转（放大几百倍）**：Router 给专家 A 打 `0.4001`、专家 B 打 `0.3999`，微小浮点差会让 SGLang 选 A、Megatron 选 B，走不同专家导致同 token 概率两边差几百倍；
    3. **推理量化与采样截断**：推理侧常开 `FP8` 或 `top_p / top_k` 截断，与训练侧 BF16 全词表分布不一致；
    4. **异步 RL 权重版本不同**：SGLang 用 `θ_10` 采样，送到 Megatron 时训练侧已更到 `θ_11`，连参数本身都不是同一版。
- **例子**：
  - **单步 GRPO 下的“致盲”对比**（`GLOBAL_BATCH_SIZE == ROLLOUT_BATCH_SIZE × N`，只更新 1 步，故当前 `θ = θ_old`）：假设异常 token 上 SGLang 概率 `0.50`、Megatron 概率 `0.001`：
    - 用更新前训练侧 `old_log_probs` 当分母：`r = 0.001 / 0.001 = 1.0` —— 分子分母都是 Megatron 自己算的，永远抵消成 `1.0`，**完全看不见两边差了 500 倍**；
    - 用 `rollout_log_probs` 当分母：`r = 0.001 / 0.50 = 0.002` —— 立刻暴露出 500 倍的训推错位。
- **衔接点**：
  - 深化 `LLM/2026-12-22-grpo-algorithm-and-loss.md`（`Q2`/`Q3`）中三个 logprob 字段与 Train-Infer Mismatch 的底层工程成因。

---

### Q3：为什么标准 PPO 成立的隐含前提是“期望下标 `q` 必须和分母 `π_old` 是同一个分布”？
- **要点**：
  - **第 1 步：期望下标 `q` 就是“实际抽样的人”**：

    $$\mathbb{E}_{y \sim q}\big[ f(y) \big] = \sum_y q(y) \cdot f(y)$$

    代码里只是对采出来的 256 条样本求平均，**谁真正生成了这 256 条样本，谁的概率分布就是下标 `q(y)`**（实际项目中 `q = π_rollout`）。
  - **第 2 步：分母必须等于下标 `q`，是为了能“约分”还原回真实目标**：
    我们真正想最大化的永远是新策略 `π_θ` 的期望收益（即按 `π_θ(y)` 加权求和 `A(y)`）。为了复用 `q` 采好的旧样本，做恒等变形——**分子分母同乘同除 `q(y)`**：

    $$\sum_y \pi_\theta(y) A(y) = \sum_y \underbrace{q(y)}_{\text{外面实际采样分布}} \cdot \frac{\pi_\theta(y)}{\underbrace{q(y)}_{\text{公式里的分母}}} \cdot A(y) = \mathbb{E}_{y \sim q}\left[ \frac{\pi_\theta(y)}{q(y)} A(y) \right]$$

    **只有外面采样分布和公式分母完全相同，两者相乘才能约分消掉（`q(y) / q(y) = 1`）**。
  - **第 3 步：一旦外面采样与里面分母不同，约分失败！**
    实际是 `π_rollout` 采的样本，分母却写成 `π_train_old` 时，展开后变成：

    $$\mathbb{E}_{y \sim \pi_{\text{rollout}}}\left[ \frac{\pi_\theta(y)}{\pi_{\text{train\_old}}(y)} A(y) \right] = \sum_y \underbrace{\frac{\pi_{\text{rollout}}(y)}{\pi_{\text{train\_old}}(y)}}_{\text{约不掉的畸变权重！}} \cdot \pi_\theta(y) A(y)$$

    你以为在优化原目标，实际每个样本都被偷偷乘上了歪掉的权重 `π_rollout / π_train_old`。
- **例子**：
  - **作弊硬币比喻**：想测均匀硬币（`0.5 / 0.5`，Megatron）的收益期望，但别人递给你的是作弊硬币（`0.9 / 0.1`，SGLang）抛出来的数据——下标 `q` 是手里真抛的作弊硬币，分母必须除 `0.9 / 0.1` 才能把作弊偏差约掉；分母若按均匀硬币除 `0.5 / 0.5`，约分失败，期望永远是歪的。

---

### Q4：标准 PPO 公式里有 TIS 吗？TIS 是如何推导并加入 PPO 的？与 `--use-rollout-logprobs` 有何区别？
- **要点**：
  - **标准 PPO 里没有 TIS**：2017 年标准 PPO 默认同引擎采样（`π_rollout ≡ π_train_old`），下面推出来的外部换元系数恒等于 `1`。
  - **TIS 如何一步步加入标准 PPO（3 步严格推导）**：
    1. **先写训练引擎体系下的标准 PPO 目标**（原汁原味，没有任何 TIS）：

       $$J_{\text{ideal}}(\theta) = \mathbb{E}_{y \sim \pi_{\text{train\_old}}} \Big[ L_{\text{PPO}}(\theta; y) \Big], \qquad r_{\text{ppo}} = \frac{\pi_{\text{train}}(\theta)(y)}{\pi_{\text{train\_old}}(y)}$$

    2. **用概率论换元恒等式把期望下标换成真实采样分布 `π_rollout`**（利用 `Σ p(y)f(y) = Σ q(y) · [p(y)/q(y)] · f(y)`）：

       $$J_{\text{ideal}}(\theta) = \mathbb{E}_{y \sim \pi_{\text{rollout}}} \left[ \underbrace{\frac{\pi_{\text{train\_old}}(y)}{\pi_{\text{rollout}}(y)}}_{\text{换元自动冒出的外部系数}} \cdot \underbrace{L_{\text{PPO}}(\theta; y)}_{\text{原封不动的标准 PPO}} \right]$$

       验证约分：把最外层 `π_rollout` 展开，与换元系数和 PPO 分母正好两两约掉，严丝合缝还原目标；且当 `π_rollout ≡ π_train_old` 时该系数为 `1`，退回标准 PPO。
    3. **加常数上限截断 `C` 防方差爆炸 → 得到 TIS（Truncated Importance Sampling）**：
       精确换元系数在分母 `π_rollout` 极小时会飙到 `50` 甚至 `1000` 把梯度炸飞；工程上按 token 级算比值并用常数 `C`（默认 `2.0`，`detach` 不求导）封顶，以极小偏差换方差稳定：

       $$J_{\text{PPO+TIS}}(\theta) = \mathbb{E}_{y \sim \pi_{\text{rollout}}} \left[ \underbrace{\text{clip}\!\left(\frac{\pi_{\text{train\_old}}(y_t)}{\pi_{\text{rollout}}(y_t)},\ 0,\ C\right)}_{\text{TIS 常数权重}} \cdot \underbrace{\min\!\left( r_{\text{ppo}} A,\ \text{clip}(r_{\text{ppo}},\ 1-\varepsilon,\ 1+\varepsilon) A \right)}_{\text{100\% 标准 PPO 目标}} \right]$$

  - **为什么 TIS 比直接换分母（`--use-rollout-logprobs`）更稳？（解耦 + 堵死单边 Clip 漏洞）**：
    - `--use-rollout-logprobs` 把“策略更新步长”与“引擎误差”揉成一个比值 `r = π_train / π_rollout` 塞进 PPO Clip；因为 PPO Clip 是单边取 `min`，当 **`A < 0` 且 `r >> 1`** 时，`min(r·A, clip(r)·A)` 会选中更小的未裁剪项 `r·A`，**PPO Clip 根本拦不住，梯度会被放大几十倍炸飞模型**！
    - `--use-tis` 把两件事彻底解耦：PPO Clip 照旧只看 `π_train / π_train_old` 管策略步长，TIS 专管“SGLang → Megatron 抽样纠偏”，且**无论 `A` 正负，离群 token 权重一律硬封顶在 `C`**（进阶变体 `icepop` / MIS 甚至直接把越界离群 token 权重置 `0` 拒采）。
- **例子**：
  - **两个具体数字反例（单步 `r_ppo = 1.0`，答错负优势 `A = -1`，`C = 2.0`）**：
    1. **场景 ①（SGLang `0.50` vs Megatron `0.001`，SGLang 过度抽样 500 倍）**：默认不修按权重 `1.0` 狠罚极低概率词易训崩；TIS 算出 `w_tis = clip(0.001 / 0.50, 0, 2.0) = 0.002`，直接把这次错位惩罚**缩小 500 倍**。
    2. **场景 ②（SGLang `0.01` vs Megatron `0.50`，SGLang 少抽 50 倍）**：`--use-rollout-logprobs` 算出 `r = 50`，带入 PPO 得 `min(50 × (-1), 1.28 × (-1)) = -50`，**PPO Clip 失效，梯度放大 50 倍炸飞**；TIS 算出 `w_tis = clip(50, 0, 2.0) = 2.0`，硬封顶防爆。
  - **`slime` 源码实现**（`slime/backends/megatron_utils/loss.py` `vanilla_tis_function`，与 `--use-rollout-logprobs` 在 `arguments.py` 中互斥）：
    ```python
    tis = torch.exp(old_log_probs - rollout_log_probs)          # pi_train_old / pi_rollout
    tis_weights = importance_weights(tis, mode="tis", low=args.tis_clip_low, high=args.tis_clip)
    pg_loss = pg_loss * tis_weights                             # 乘在标准 PPO loss 外面
    ```
  - **何时需要开**：4×4090 D 跑 `0.8B` 同步 1-step GRPO 时实测 `abs_diff = 0.0189`（`ratio ≈ 0.98–1.02`），影响极小可不开；到 MoE、FP8 Rollout、长 CoT 或异步 RL 时必开。

---

### Q5：模型扩到 32B/70B 或集群扩到 32/64 卡时，同步 Colocate 为什么会卡死？如何系统 + 算法协同优化？
- **要点**：
  - **同步 Colocate 的 3 大物理瓶颈**：
    1. **PCIe Offload 搬运暴涨**：70B BF16 权重 `140 GB` + 优化器 `840 GB` ≈ 近 `1 TB`，每轮切换经 PCIe 来回搬运耗时数十秒至 1–2 分钟（参考 `2026-12-09-qwen35-9b-grpo-gsm8k-speedup.md` 中 9B 实测 `offload+wake_up = 34.41s` 已占整轮 36%）；
    2. **长尾 Rollout 拖垮全集群（同步气泡）**：一批长 CoT 中 95% 30s 生成完，1%–5% 难题思考到 16K–32K 需 180s，同步屏障下其余 60+ 张卡原地空等 150s；
    3. **跨机权重广播过重**：70B BF16 权重达 `140 GB`，每步全量广播打满网络带宽。
  - **3 招系统 + 算法协同优化**：
    1. **训推分离 + 1-step 异步（One-step Off-Policy）**：物理拆卡（如 48 推理卡 + 16 训练卡）常驻显存彻底消灭 PCIe offload；推理卡用 `θ_0` 采 Batch 2 的同时，训练卡拿 Batch 1 训出 `θ_1` 并经专用 NCCL 组异步广播（滞后仅 1 步，吞吐近翻倍且不易训崩；若滞后 5–10 步则严重 off-policy 易崩）；
    2. **发送端先量化 FP8 + bucket 流式重叠**：推理若用 FP8，在 Megatron 发送端就地量化再广播，70B 通信量从 `140 GB` 直接**减半到 `70 GB`**，并用异步流重叠拼装与广播；
    3. **长尾 Partial Rollout（跨更新续跑）+ 算法纠偏**：新权重到达时暂停未完成长请求、保留已生成 token 换新权重续写（避免空等或强行 abort 丢弃长难题导致模型短视），同时记录真实 `rollout_log_probs` 并开启 `--use-rollout-logprobs` 或 TIS 兜底 off-policy 偏差。
- **例子**：
  - **同步分离 vs 1-step 异步时间线**：
    ```text
    同步分离：
    推理卡：[=== 采 Batch 1 ===][   发呆等训练   ][=== 采 Batch 2 ===]
    训练卡：[   发呆等采样   ][== 训 Batch 1 ==][   发呆等采样   ]

    1-step 异步（两边全速满转）：
    推理卡：[== 用 θ0 采 B1 ==][== 用 θ0 采 B2 ==][== 用 θ1 采 B3 ==]
    训练卡：                   [= 拿 B1 训出 θ1 =][= 拿 B2 训出 θ2 =]
                                                 ↑ 训完 θ1 立刻经专用 NCCL 组广播
    ```

---

### Q6：「放宽 `flush_cache` 周期」（PipelineRL / `--flush-cache-interval`）是什么意思？要解决什么问题？怎么解决的？
- **要点**：
  - **含义**：在 `slime` 中通过 `--flush-cache-interval`（见 `docs/zh/get_started/usage.md`）控制权重同步时隔几次才做完整 `abort + flush_cache`：
    - `1`（默认）：每次更新都中断生成、清空 KV、更新权重再恢复；
    - `N > 1`（如 `8`）：每 `N` 次更新才完整清一次，其余 `N - 1` 次原地保留 KV；
    - `<= 0`：每次都原地暂停并保留 KV（不主动全清）。
  - **要解决什么问题**：在训推分离 + 全异步 RL 下，推理卡持续跑 8K–32K 长 CoT，训练卡每隔几十秒就推新权重；若每次都强行 `abort + flush_cache`，写到第 6000 token 的半成品被清空，恢复后必须把前 6000 token **重头 Prefill 一遍**，造成算力巨废、吞吐锯齿抖动与长题饥饿。
  - **怎么解决的（3 步配合）**：
    1. **平时更新走原地暂停保 KV**：调 SGLang `pause_generation(mode="in_place")` 原地冻结 → 覆写新权重 → 沿用显存里已有 KV 无缝继续 Decode（零重算）；
    2. **控制旧 KV 老化上限**：设周期 `N`（如 `8`）定期全清一次（被打断的未完成请求由 async worker 自动重排队），把 KV 陈旧度封死在 `≤ N - 1` 步；或加 `--sglang-disable-radix-cache` 关掉跨请求公共前缀复用，只保留单条在途请求自己的 KV（写完自然释放，防高频前缀无限期用老 KV）；
    3. **算法侧必须配 `--use-rollout-logprobs`（或 TIS）**：跨更新样本前半段是旧权重 + 旧 KV、后半段是新权重 + 旧 KV，必须用每个 token 实际生成时的 `rollout_log_probs` 做重要性采样修正。
  - **与 Q1“同步前必清 KV”不矛盾**：同步 Colocate（4 卡）追求严格 on-policy 且切去训练本就要释放推理 KV 池，必用 `interval = 1`；大集群全异步 PipelineRL 用“可控范围内的轻微旧 KV 误差（算法侧兜底）”换取“不打断长 CoT、零重复 Prefill”的高吞吐。
- **例子**：
  - `slime` 全异步 PipelineRL 典型配置：
    ```bash
    --flush-cache-interval 8 \
    --use-rollout-logprobs
    ```

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` 为什么 RL 中会出现“训推不一致（Train-Infer Mismatch）”？怎么监控并区分“正常算子误差”与“权重同步静默 Bug”？**
   - **答题抓手**：成因包括推理/训练内核与 BF16 累加顺序差、FP8 量化、MoE 路由翻转与 `top_p` 截断；日常看 `train_rollout_logprob_abs_diff`（正常 `~0.01–0.02`，如 Run 2 全程 `0.0189`；静默错位会飙到 `0.1+`），新模型适配期开 `--check-weight-update-equal` 逐张量核对。
2. **`[面经高频]` 面对训推不一致或异步 Off-Policy 偏差，`--use-rollout-logprobs`、TIS（截断重要性采样）和 MIS/IcePop（掩码拒采）有什么区别？怎么选？**
   - **答题抓手**：直接换分母在 `A < 0, r >> 1` 时单边 PPO Clip 拦不住会炸梯度；TIS 将 PPO 步长与引擎偏差解耦，外部乘 `clip(π_train_old / π_rollout, 0, C)` 硬封顶控方差；MIS/IcePop 对越界离群 token 直接置 `0` 拒采，在 MoE / FP8 场景下更稳。
3. **`[面经高频]` 异步 RL（1-step Off-Policy / PipelineRL）里，如何平衡“不打断长尾的系统吞吐”与“数据新鲜度（Staleness）”？**
   - **答题抓手**：限制版本滞后上限（如 1-step 异步或丢弃过旧轨迹）、长尾用 Partial Rollout + 周期性 `--flush-cache-interval N`（如 `8`）或 `--sglang-disable-radix-cache` 限制旧 KV 存活步数，并配套 `--use-rollout-logprobs` / TIS 兜底梯度。
4. **`[延伸追问]` 新接入 Qwen3.5（混合 GDN 架构）跑 RL 几步就训崩，怀疑是权重同步问题，怎么按闭环排查？**
   - **答题抓手**：① `--num-rollout 0` 对比 SGLang 与原生 HF 基线排模板/推理 bug；② 开 `--check-weight-update-equal` 跑 1 步查 GDN/门控/Norm 权重是否漏映射或 TP 错位；③ 跑 5–10 步确认 `train_rollout_logprob_abs_diff` 稳在 `~0.01–0.02` 后，再转查 reward / KL / 学习率。
