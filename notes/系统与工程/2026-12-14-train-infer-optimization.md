---
title: 训练推理优化
date: 2026-12-14
category: 系统与工程
tags: [GRPO, FlashAttention, CUDA-Graph, 共享内存, 后训练]
---

### Q1：为什么 RTX 4090 D（sm_89）训 Qwen3.5-0.8B 不能用 FlashAttention、必须回退 unfused？为什么 SGLang 推理不受影响？
- **要点**：
  - **硬件限制**：RTX 4090 D（`sm_89`）单 SM 共享内存（SRAM）上限仅 **99 KB**（A100 为 164 KB，H100 为 228 KB）。Qwen3.5-0.8B 的 `head_dim = 256`（>192），FlashAttention-2 **反向传播**需在 SRAM 中同时缓存 `Q, K, V, O, dO, dQ, dK, dV`，99 KB 装不下，因此官方限制 `head_dim > 192` 的 backward 仅支持 `sm_80/90/100+`。
  - **三种后端与 `thd`**：`flash`（FA2）被禁用，`fused`（cuDNN 9.14）在 `sm_89 + head_dim=256 + thd`（动态变长打包布局）下也不支持，因此改 `--attention-backend auto` 后回退到 `unfused`——即**标准展开版 Attention**，显式在显存物化并读写 $L \times L$ 注意力矩阵与 mask（显存 $O(L^2)$）。
  - **影响范围有限**：Qwen3.5-0.8B 24 层中仅 **6 层**为 Full Attention（其余 18 层 GDN 仍走 `fla` 融合算子），且**数值完全等价**。
  - **为什么 SGLang 推理不受影响**：SGLang 只做**前向推理（Forward）**，不需要反向缓存梯度，99 KB 放得下前向 `Q, K, V, O`；且 SGLang 使用独立的纯前向推理后端（FlashInfer / Triton PagedAttention），Decode 阶段每次 `q_len = 1` 更无此瓶颈。
- **例子**：
  在 4×4090 D 上回退 `unfused` 后，训练遇到两类连锁 OOM：① 248,320 大词表 logits（`4096 × 248320 × 4B = 3.79 GiB`）叠加 `unfused` 激活 → 用 `--recompute-granularity full --log-probs-chunk-size 1024` 解决；② 训练集混有 39 万字符脏 prompt 导致 $O(L^2)$ mask 单次申请 **11.89 GiB** OOM → 加 `--rollout-max-prompt-len 2048` 根治。
- **衔接点**：
  面试问“消费级卡训大模型踩过什么坑 / FlashAttention 原理”可直接以此为实战案例。

### Q2：什么是 GPU 共享内存（SRAM）？在训练与推理中分别起什么作用？
- **要点**：
  - **存储层级**：显存（HBM，48 GB，带宽 ~1 TB/s）= 大冷库；片上共享内存（SRAM，99–228 KB/SM，带宽 ~15–20+ TB/s）= 灶台手边的备菜台。算子优化的核心是把数据分块搬进 SRAM 一次算完，减少反复读写 HBM。
  - **训练阶段**：标准 `unfused` Attention 反复把 $O(L^2)$ 中间矩阵写回 HBM；FlashAttention 通过 **Tiling 分块 + Online Softmax** 将中间结果留在 SRAM，显存降为 $O(L)$。反向传播因需额外缓存梯度块，对 SRAM 容量更敏感。
  - **推理阶段**：Prefill（一次处理整段 prompt）是 **Compute-bound**；Decode（逐 token 生成，`q_len=1`）是 **Memory-bandwidth-bound** 和 **CPU 发射延迟受限**，读一次权重服务更多并发请求（如 `rbs: 32 → 64`）才能吃满显存带宽。
- **例子**：
  4090 D 上将单卡并发从 32 提至 64（配 `cuda_graph_max_bs_decode=72`），读一次 0.8B 权重同时服务 64 条请求，单卡生成吞吐从 944 tok/s 提升至 **1,580 tok/s**。

### Q3：GRPO / PPO 的 Clip（0.8 / 1.2）、Clip-Higher（1.28）怎么起作用？为什么 RLVR 常设 kl_coef=0？
- **要点**：
  - **核心机关（选中常数 = 梯度变 0 = 踩刹车）**：目标函数 $J = \min(r \cdot A,\; \mathrm{clip}(r, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) \cdot A)$，其中 $r = \pi_{\text{new}} / \pi_{\text{old}}$。
    - **何时触发**：不是代码主动乘 1.2/0.8，而是**同一批 rollout 数据连续做多次参数更新**（切 mini-batch、`ppo_epochs > 1` 或异步 off-policy）导致 $r$ 偏离 `1.0` 时才触发。若每批数据只更新 1 步（严格 on-policy），$r \approx 1.0$，`pg_clipfrac` 为 `0.0`。
    - **上限 `1.2`（好词 $A > 0$ 的上涨刹车线）**：当 $r > 1.2$ 时，$\min$ 选中常数 $1.2 A$，梯度变 0 停涨。
    - **下限 `0.8`（坏词 $A < 0$ 的下跌刹车线）**：因负号下 $-0.8 < -0.5$，当 $r < 0.8$ 时，$\min$ 选中常数 $0.8 A$，梯度变 0 停跌，防止把答错句子里的正常语法词一并压死到 0 导致策略崩塌。
  - **对称裁剪 `1.2` 导致熵坍塌，以及 Clip-Higher（`1.2 → 1.28`）的原理**：
    - 撞线条件 $r \le 1.2$ 移项等价于 $\pi_{\text{new}} \le 1.2 \times \pi_{\text{old}}$（乘法上限，非加法）。高频词涨幅远大于低频词，迅速霸占总和为 1 的概率空间，分布变尖刺（熵趋近 0），导致同一题采样一模一样、`zero_std` 失去梯度。
    - 放宽上界到 `1.28` 时，任何词的概率天花板都是 `1.0`，高频词原本就摸不到 `1.20`，**吃不到额外红利**；多出来的 `0.08` 空间几乎全给了低频探索词（涨幅从 +20% 提至 +28%，提速 40%）。下界仍守 `0.8` 以防压崩分布。
  - **为什么 RLVR 常设 `kl_coef=0, kl_loss_coef=0`**：① 确定性规则 Verifier 难靠胡话骗分；② 任务本身需大幅改变行为分布（如压缩啰嗦输出、提升多约束遵循）；③ 省掉一整份 Reference Model 显存与前向耗时。工程上靠极小学习率（`1e-6`）+ 高频独立 OOD 评测（IFBench）+ 定期 checkpoint 择优兜底。
- **例子**：
  - **好词撞线过程**（高频词 A 旧概率 `0.75`，低频词 B 旧概率 `0.01`）：
    - 词 A：`0.75 → 0.85`（$r=1.13 < 1.2$，继续涨）→ `0.92`（$r=1.227 > 1.2$，超 `0.75 × 1.2 = 0.90` 撞线刹车，累计自由涨 `+0.15`）。
    - 词 B：涨到 `0.012`（才涨 `+0.002`）即满足 $0.012/0.01 = 1.2$ 撞线刹车。
  - **为什么高频词吃不到 Clip-Higher（`1.20 → 1.28`）的红利**：
    - 旧概率 `0.85` 的高频词，就算推到概率上限 `1.0`，最大比值 $r_{\max} = 1.0 / 0.85 \approx 1.176 < 1.20$，本来就摸不到 `1.20`，放到 `1.28` 对它毫无影响；
    - 旧概率 `0.01` 的低频词，理论最大比值 $1.0 / 0.01 = 100$，放到 `1.28` 后可直接多涨一截（`0.012 → 0.0128`）。
  - **坏词撞线过程**（词 C 旧概率 `0.50`，$A=-1$）：`0.50 → 0.43`（$r=0.86$）→ `0.35`（$r=0.70 < 0.8$，跌破 `0.50 × 0.8 = 0.40`），$\min(-0.5, -0.8) = -0.8$ 选中常数，梯度变 0 停跌。

### Q4：Decode 历史长度在变，如何利用 CUDA Graph？它对单个输入 token 到底做了什么？
- **要点**：
  - **CPU 与 GPU 的分工（任务队列模型）**：PyTorch / SGLang 的 Python 代码跑在 **CPU** 上，每遇到一个算子，CPU 需跑 Python、检查形状、打包指令塞进 GPU 任务队列（每条 5–15 μs）；GPU 从队列取指令并行计算。
  - **为什么小模型 Decode 会“GPU 干等 CPU”**：每生成 1 个 token 需穿过 24 层约 **300 个小算子**。0.8B 在 4090 D 上算单个算子仅 ~2 μs，吃空队列的速度远快于 CPU 塞指令的速度（10 μs），导致 GPU 反复停顿等待。
  - **CUDA Graph 对单个 token 做的事**：**不改变任何数学计算**，而是在启动时把 300 个算子的调用顺序与固定地址打包录成 1 张静态图；生成每个 token 时 CPU 只塞 **1 条“重播”指令**（~5 μs），GPU 一口气连续跑完 300 个算子，彻底消灭 CPU Launch Overhead。
  - **序列历史长度不同怎么复用静态图（3 个机关）**：
    1. **95% 算子只看 Batch Size $B$**：Decode 每条请求只进 1 个新 token（`q_len=1`），输入恒为 `[B, hidden_size]`，Norm/Linear/MLP 与历史长度无关。
    2. **固定地址 Buffer + Kernel 内部循环**：把变化的 `positions[B]`、`seq_lens[B]` 原地覆盖写进固定显存地址（几 KB），Attention Kernel（FlashInfer / PagedAttention）启动后由 GPU 线程自己在内部读取 `seq_lens[i]` 动态循环访问 KV 池，外层图结构纹丝不动。
    3. **Batch Size 分档 + Padding**：预录少量档位（如 `1, 2, 4, 8, ..., 72`），实际并发按最近大档位补齐假请求回放，算完丢弃；若并发超最大档位则回退 `cuda graph: False`。
- **例子**：
  原脚本 `--sglang-cuda-graph-max-bs 16` 小于单卡并发（32/64），导致约 35% Decode 回退 eager mode；调为 `--sglang-cuda-graph-max-bs-decode 72` 后，Decode 100% 命中 CUDA Graph（capture 仅 2.2s / 0.43 GB），单轮生成提速 15%–25%。
