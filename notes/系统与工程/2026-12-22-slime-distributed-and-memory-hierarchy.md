---
title: 训推一体分布式架构、Colocate 权重同步与 GPU 存储层级
date: 2026-12-22
updated: 2026-12-31
category: 系统与工程
tags: [SGLang, Megatron, Colocate, 权重同步, GQA, PCIe与NVLink, GPU存储层级, 并发监控, 显存估算, verl, vLLM, Offload]
---

### Q1：推理引擎（SGLang Engine）负责做什么？DP / TP / PP 的区别是什么？为什么一般 1 卡 1 引擎最快？
- **要点**：
  - **SGLangEngine 职责**：负责 Rollout 采样与 Eval 评测，维护权重、KV Cache/状态池、CUDA Graph、continuous batching、输出 `rollout_log_probs`，每轮通过 `update_weights` 接收 Megatron 新权重，在 `--colocate` 下训练时释放显存让位。
  - **DP / TP / PP 区别**：
    - **DP（数据并行）**：每份副本存完整模型，各自处理不同数据；
    - **TP（张量并行）**：把**同一层**权重切到多卡同时算，层内频繁 AllReduce；
    - **PP（流水线并行）**：把**不同层**切到不同卡接力传递（PP 不是 TP）。
  - **“多卡一引擎” vs TP**：`--rollout-num-gpus-per-engine N` 是资源分组方式，对稠密模型默认等价于该引擎内部 `TP=N`（超大 MoE 还可组合 TP+EP/DP Attention/PP）。
  - **为什么 RL 吞吐优先选 1 卡 1 引擎（纯 DP）**：只要单卡装得下模型且 KV 充裕，纯 DP 零跨卡通信、吞吐近似线性扩展；多卡 TP 在 PCIe 无 NVLink 机器上层内 AllReduce 延迟远大于切分收益。仅当单卡装不下模型/KV（如 27B/70B）或有 NVLink 且需压低 16k–32k 超长 CoT 单条延迟时才用多卡一引擎。
- **例子**：
  - `4×RTX 4090 D (48 GB, PCIe, NCCL_P2P_DISABLE=1)` 跑 `Qwen3.5-0.8B`（权重 ~1.6 GB）：推理用 `--rollout-num-gpus-per-engine 1`（`4 引擎 DP=4 × TP=1`），训练用 Megatron `DP=4 × TP=1 × PP=1 × CP=1`。

---

### Q2：GQA 为什么在 `num_query_groups=2` 时不能设 `TP=4`？（含完整张量推演与 PyTorch 代码）
- **要点**：
  - TP 在 Attention 层按头均分 Q/K/V 权重，强制要求 `num_attention_heads % TP == 0` 且 `num_query_groups % TP == 0`。
  - 当 `n_q=8, n_kv=2` 时：`TP=2` 每卡分 `4Q + 1KV` 刚好整除；`TP=4` 时 `2 ÷ 4 = 0.5` 无法均分（Megatron 直接报错；推理侧即使强行复制 KV 头也会浪费一半 KV Cache 且平添 AllReduce 延迟）。
  - **GQA 核心**：介于 MHA（`n_kv=n_q`）与 MQA（`n_kv=1`）之间，每 `n_q / n_kv` 个 Q 头共享 1 组 K/V 头，大幅省 KV Cache 且几乎不掉点。
- **例子**：
  - 模拟 `B=1, L=4, D=1024, d_h=128, n_q=8, n_kv=2`（每 4 个 Q 头共享 1 组 K/V）：
    1. 输入 `X: [1, 4, 1024]` → 投影 `Q: [1, 4, 1024]`（8 头）、`K, V: [1, 4, 256]`（2 头，**KV Cache 直省 75%**）；
    2. 切头加 RoPE：`Q: [1, 8, 4, 128]`，`K, V: [1, 2, 4, 128]`；
    3. `Q0~Q3` 共享 `K0/V0`，`Q4~Q7` 共享 `K1/V1`（FlashAttention 内核按 `q_head // 4` 索引，免物理复制），同组不同 Q 头注意力权重仍独立；
    4. `Scores: [1, 8, 4, 4]` → Causal Mask + Softmax → 乘 V 得 `[1, 8, 4, 128]` → 拼回 `[1, 4, 1024]` 过 `W_O`。
  ```python
  groups = n_q // n_kv
  k_exp = k.repeat_interleave(groups, dim=1)  # [B, n_q, L, d_h]
  v_exp = v.repeat_interleave(groups, dim=1)
  scores = torch.matmul(q, k_exp.transpose(-2, -1)) / (d_h ** 0.5)
  causal_mask = torch.triu(torch.ones(L, L, device=q.device, dtype=torch.bool), diagonal=1)
  weights = torch.softmax(scores.masked_fill(causal_mask, float("-inf")), dim=-1)
  out = torch.matmul(weights, v_exp).transpose(1, 2).contiguous().view(B, L, n_q * d_h)
  ```

---

### Q3：Colocate（共置）和训推分离架构怎么选？权重怎么同步？GPU 显存和 Host RAM 里分别存什么？
- **要点**：
  - **Colocate vs 分离**：
    - **Colocate**：SGLang 与 Megatron 共用全部 GPU 串行分时复用（Rollout → SGLang `offload` → Megatron `wake_up` 训练 → `update_weights`）。卡少时吃满全部 GPU、无空转；代价是每轮有数秒 CPU↔GPU 切换开销且只能同步。
    - **Disaggregated（分离）**：推理卡池与训练卡池隔离、零 offload、支持异步流水线；卡少时同步拆卡易出现快侧空转，通常 **16/32 卡以上**才显优势。
  - **权重同步机制（绝不走磁盘）**：
    1. 按层/bucket 流式聚合与 Resharding（适配两侧 TP/PP 与权重命名）；
    2. Colocate 同卡走 **CUDA IPC 句柄**（`/update_weights_from_tensor`）显存直传；分离跨卡/跨机走专用 **NCCL 通信组**广播；
    3. 同步前必须暂停生成并 **`flush_cache`** 清空旧权重 KV Cache，防新旧混用；
    4. 校验手段：盯 `train_rollout_logprob_abs_diff`（正常 `~0.01–0.02`，同步错位会瞬间飙升），调试期可开 `--check-weight-update-equal`。
  - **4 卡 Colocate 存储清单**：
    - **GPU 显存（48 GB/卡，动态切换）**：
      - 推理期：0.8B bf16 权重（~1.6 GB）+ KV/Mamba 静态池（`mem_fraction_static=0.5`, ~22 GB）+ CUDA Graph（`max_bs=72`, ~0.43 GB）+ 临时缓冲；
      - 训练期：Actor bf16 权重 + FP32 主权重/梯度/Adam 状态（DP=4 切分）+ Ref 权重（~1.6 GB）+ 激活值与 6 层 `unfused` mask + 分块词表 logits（`chunk=1024`, ~1 GB）。
    - **Host RAM（360 GB）**：`sleep` 卸载的 Megatron 权重与 Adam 状态、Ray Object Store（跨进程传递样本/log_probs/reward）、数据集/规则校验器（`IFBench`/`open-instruct`/`nltk_data`）与 Checkpoint 导出缓冲。
- **例子**：
  - 4×4090 D 实测：0.8B `update_weights`（CUDA IPC）仅 **~0.45–0.5s**，`sleep (~3.3s) + wake_up (~1.6s) + update_weights (~0.47s)` 整套切换约 **5.6s/轮**（占 `rbs=64` ~40s/轮的 ~14%）。
  - 参数对比：共置 `--actor-num-nodes 1 --actor-num-gpus-per-node 4 --colocate`；分离（2+2）去掉 `--colocate` 设 `--actor-num-gpus-per-node 2 --rollout-num-gpus 2`。

---

### Q4：高并发/低并发怎么看？`full token usage`、`mamba usage`、KV Cache 满与 `#queue-req` 如何观测？
- **要点**：
  - **单引擎峰值并发估算**：`(rbs × n) / 引擎数`。低并发（1–16/引擎）Memory-bound、极依赖 CUDA Graph；中高并发（32–128/引擎）读一次权重服务多请求、吞吐高；过载并发出现 `#queue-req > 0`。
  - **混合架构的双池占用（`HybridReqToTokenPool`）**：`Qwen3.5-0.8B` 有 6 层 Full Attention + 18 层 GDN 线性注意力：
    - `full token usage = #full token / max_total_num_tokens`（6 层 KV Cache，含 RadixCache 前缀缓存）；
    - `mamba usage = mamba num / 总状态槽位容量`（18 层 GDN 循环状态槽，**只按并发条数与前缀快照算，与序列长度无关**）。
  - **KV Cache 打满与 Retract**：`已用 KV = 并发数 × 平均序列长度 × 单 token KV 体积`。满了先触发 `#queue-req > 0`，再满则触发 **Retract（驱逐半成品 KV 回队列，重头 Prefill，吞吐暴跌）**。安全红线 **`< 0.85`**；应对为调大 `--sglang-mem-fraction-static`、降并发或加卡。
  - **观测位置**：Rollout 期看 `$RUN_DIR/logs/train.log` 的 `Decode/Prefill batch` 行（线上看 Prometheus `/metrics`）及 TensorBoard 的 `perf/request/queue_time/*`；训练期看显存峰值、`perf/actor_train_time`、`perf/wait_time_ratio`、`grad_norm`、`entropy_loss`。
- **例子**：
  - 当前 `rbs=64, n=4, 4 引擎`：峰值并发 `64`（实测 `#running-req` 59，IFBench 75），长尾呈 `~60→30→16→8→1` 衰减；0.8B 6 层 Attention 48 GB 划一半存 `63 万` token，仅占 `3%–8%`（反而是 `mamba usage` 先到 `39%`），Decode `#queue-req=0`、`queue_time/mean 12–39ms`；换 14B 纯 Transformer（剩 ~10 GB ≈ `8 万` token）跑 32 并发长 CoT 到 `2,500` tok 即 100% 爆满。

---

### Q5：SRAM、HBM/GDDR、Host RAM 三级存储如何流动？PCIe 与 NVLink 有什么区别？
- **要点**：
  - **三级存储金字塔**：
    - **SRAM（片上 Shared Memory/寄存器）**：SM 内部，KB–MB 级（4090 D `sm_89` 最大配置 100 KB / 可用 99 KB/SM；A100 164 KB；H100 228 KB），~20+ TB/s；
    - **HBM / GDDR（显存，48 GB）**：~1–3 TB/s（4090 D GDDR6X ~1 TB/s）；
    - **Host RAM（360 GB）**：经 PCIe 连接（~32–64 GB/s）。
  - **单轮 GRPO 四阶段瓶颈**：① Prefill（显存↔SRAM）受 **FLOPS** 限制；② Decode（显存↔SRAM 反复搬权重/KV）受 **显存带宽 + CPU Launch** 限制；③ Colocate `sleep/wake_up`（Host RAM↔显存）受 **PCIe 带宽**限制（~5s/轮）；④ Megatron 训练受 **SRAM/显存容量 + 卡间互联**限制，权重同步走显存内 **CUDA IPC**（~0.47s）。
  - **PCIe vs NVLink**：PCIe 4.0 x16 双向约 `64 GB/s`（跨 NUMA 实测常 `10–25 GB/s`），适合 DP 不适合高频 AllReduce 的 TP；NVLink 专用直连（A100 `600 GB/s`、H100 `900 GB/s`，10–15 倍于 PCIe），适合大模型 TP/EP。
- **例子**：
  - 392/425 机 `4×RTX 4090 D` 为**纯 PCIe 无 NVLink**（40 系已取消 NVLink），`nvidia-smi topo -m` 呈 `NODE`（0↔1, 2↔3）与跨组 `SYS`，需设 `NCCL_P2P_DISABLE=1`，直接决定了推理用 4 个 1 卡 DP 引擎而非多卡 TP。

---

### Q6：如何判断给定参数量的模型能否在指定 GPU 显存与主机内存上跑 RL 训推一体？
- **要点**：
  - **核心原则（`--colocate` 分时复用，峰值取大而非相加）**：Rollout 与训练交替上卡、不活跃方 offload 到 Host RAM，因此需分别核验三张账本：① 训练态单卡峰值显存 `≤ 单卡显存`；② 推理态单卡峰值显存 `≤ 单卡显存`；③ Host RAM `≥` 全部 offload 权重 + 优化器状态 + 运行缓冲。
  - **账本 1：训练态单卡显存（最易 OOM）**：记参数量为 `P`，混合精度（BF16 权重 + FP32 梯度累积 + FP32 AdamW）的静态显存总计 **`18P` 字节**：
    - BF16 权重 `2P` + FP32 梯度（`--accumulate-allreduce-grads-in-fp32`）`4P` + AdamW 状态（FP32 主权重 `4P` + 一阶矩 `m` `4P` + 二阶矩 `v` `4P`）`12P`；
    - **并行切分（总卡数 `N = TP × DP`）**：不开分布式优化器时每卡需完整 `18P / TP`；开启 `--use-distributed-optimizer` 后优化器状态按总卡数均摊为 `12P / N`，单卡静态近似降至：
      $$\text{Static}_{\text{per-GPU}} \approx \frac{2P + 4P_{\text{grad\_buf}}}{\text{TP}} + \frac{12P}{\text{TP} \times \text{DP}}$$
      （PCIe 无 NVLink 机器优先 `TP=1 + 分布式优化器`，避免层内高频 AllReduce；显存仍紧再降 `--max-tokens-per-gpu` 或切 `TP=2`）；
    - **动态显存与 Ref 模型**：开启全量重计算（`--recompute-granularity full --recompute-num-layers 1`）把激活压至 ~`2–4 GB`；大词表模型必须配 `--log-probs-chunk-size`（如 `1024/512`）避免 `T × V × 4 B` 的 logits 峰值爆炸（详见同目录 `2026-12-22-grpo-oom-and-flash-attention.md` 的 `Q1`/`Q2`）；Ref 模型只在算 `ref_log_probs` 时加载 BF16 权重（`2P`，无梯度与优化器），不与反向传播峰值叠加；再预留 `3–5 GB` CUDA 上下文与碎片余量。
  - **账本 2：推理态单卡显存（SGLang Rollout）**：无梯度和优化器，只需 `BF16 权重 (2P / 引擎卡数) + KV Cache / GDN 状态池 + CUDA Graph`。按 `--sglang-mem-fraction-static` 划出静态池后，减去权重即为 KV/状态余量（GQA + 混合线性注意力极其省 KV）。
  - **账本 3：Host RAM（CPU Offload）**：估算 `Megatron 分布式优化器与权重备份 + Ref 权重 + 各 SGLang 引擎权重副本 + Ray/系统缓冲`，确保留足余量。
  - **经验口诀与实测校核**：开分布式优化器 + 全量重计算时，全参训练总显存粗估为 **`18P ~ 24P` 字节**；理论过关后务必用 `--num-rollout 2` 跑 2 步实测 `nvidia-smi` 峰值，同时核对数据盘能否装下训练 checkpoint（1 份含优化器 checkpoint 约 `16P–18P`）。
- **例子**：
  - **实算 `Qwen3.5-4B`（`scripts/models/qwen3.5-4B.sh`：`32` 层、`hidden_size=2560`、`num_query_groups=4`、`vocab_size=248320`，`P ≈ 4.2B`）在 `4×48 GB (192 GB) 4090 D + 360 GB RAM` 上跑 `--colocate` GRPO**：
    1. **训练态**：不切分静态 `18P ≈ 75.6 GB/卡`（直套 0.8B 的 `TP=1` 无分布式优化器必 OOM）；开启 `--use-distributed-optimizer` 后：
       - `TP=1, DP=4`：权重 `8.4 GB` + 优化器 `50.4 ÷ 4 = 12.6 GB` + 梯度缓冲（~`4–16 GB`）→ 静态 ~`25–30 GB`，叠加全量重计算激活（`2–4 GB`）+ 分块 logits（不切块 `4096 × 248320 × 4 B ≈ 4.07 GB` 反向翻倍，设 `chunk=1024/512` 锁在 `1–2 GB`）+ 碎片，单卡峰值约 **`34–40 GB / 48 GB`**（偏紧可降 `--max-tokens-per-gpu 2048`）；
       - `TP=2, DP=2`：权重与梯度缓冲再减半，单卡峰值约 **`25–31 GB / 48 GB`**（余量充裕，代价是 PCIe 下 `TP=2` 通信变慢）。
    2. **推理态（`--rollout-num-gpus-per-engine 1`）**：单卡权重仅 `8.4 GB`，设 `--sglang-mem-fraction-static 0.55–0.6`（`26–29 GB`）仍剩 `~18–20 GB` 给 KV Cache/GDN 状态，跑 2048/4096 序列绰绰有余。
    3. **主机内存**：分布式优化器（~`50–67 GB`）+ Megatron/Ref 权重 + 4 个 SGLang 引擎备份（`4 × 8.4 ≈ 34 GB`）+ Ray/系统开销，总峰值约 **`110–150 GB << 360 GB`**。
    4. **隐形卡点核对**：显存与内存均够用，但 1 份 4B Megatron checkpoint 约 `60–70 GB`，需提前确保数据盘剩余空间足够（425 机原剩 `49 GB`，需清旧 `checkpoints/` 腾出 `80 GB` 或扩容）。
- **衔接点**：
  - 与本篇 `Q3`（Colocate 内存清单定性盘点）及同目录 `2026-12-22-grpo-oom-and-flash-attention.md`（事后 OOM 排障、`full recompute`、`--log-probs-chunk-size`）形成“事前容量估算 → 架构切分 → 事后 OOM 排查”闭环。

---

### Q7：`ROLLOUT_GPU_MEM_UTIL`（vLLM `gpu_memory_utilization`）是做什么的？为什么 Colocate 开启 Offload 后才能放开到 `0.5~0.6`？
- **要点**：
  - **参数映射与核心作用**：`verl` 启动脚本中的 `ROLLOUT_GPU_MEM_UTIL` 直接透传给 `actor_rollout_ref.rollout.gpu_memory_utilization`，用于限定 **vLLM 最多可占用单张 GPU 总显存的比例**（按**整卡总显存**计算，而非当前剩余显存）。
  - **KV Cache 显存池预分配公式**：vLLM 初始化 profiling 时加载权重、估算峰值激活与 CUDA Graph 开销，然后把剩余额度**一次性预分配**为 PagedAttention 的 KV Cache block 池：
    $$\text{KV Cache 池} = (\text{单卡总显存} \times \text{gpu\_memory\_utilization}) - \text{模型权重} - \text{推理峰值激活/CUDA Graph 开销}$$
  - **为什么开了 `param_offload + optimizer_offload`（`RESIDENT=0`）才能放开到 `0.5~0.6`**：
    - **不开 offload（`RESIDENT=1` 常驻模式）**：Rollout 期间 FSDP2 Actor 的权重、梯度、AdamW 状态与 Ref 模型依然常驻 GPU，挤占大量显存；此时若把 `gpu_memory_utilization` 设高会直接 OOM，只能被迫压到 ~`0.3`，导致 KV Cache 空间极小。
    - **开启 `param_offload=True + optimizer_offload=True`（`RESIDENT=0`）**：进入 Rollout 前训练状态被卸载到主机内存（Host RAM），GPU 显存腾空，vLLM 可安全吃到 `0.5~0.6`；Rollout 结束后 `PPOTrainerSync.on_sample_end()` 调用 `sleep_replicas()` 释放权重与 KV Cache，再把显存交还给 FSDP2 训练。
  - **设太低 / 设太高的边界后果**：
    - **设太低（如 `0.3`）**：扣除权重后 KV Cache 池过小，长回复（如 `2048` tokens）高并发时易耗尽 block，触发排队或 **Preemption（抢占：Swap 换出或 Recompute 重算）**，拖慢 Rollout 吞吐；
    - **设太高（如纯推理常用的 `0.85~0.9`）**：Colocate 下同卡仍需给 PyTorch/CUDA Context、未 offload 的 Ref 分片、NCCL 缓冲、显存碎片及 `update_weights` 临时通信 bucket 留余量，拉太满极易 OOM，通常控在 `0.5~0.65` 后按实测余量微调。
- **例子**：
  - **4B 模型在 `4×A800-40GB + 128 GB RAM + PHB`（`GEN_TP=1, FSDP_SIZE=4`）上算账**：
    - BF16 下 4B 权重约 `8 GB`（`4B × 2 B`），开启 `param_offload + optimizer_offload`（128 GB RAM 轻松装下 ~`64 GB` 训练状态）；
    - 设 `ROLLOUT_GPU_MEM_UTIL = 0.5 ~ 0.6`，vLLM 单卡总预算为 `40 GB × (0.5 ~ 0.6) = 20 ~ 24 GB`；
    - 扣除 `8 GB` 权重后剩约 `12–16 GB`（再扣 `1–2 GB` 激活/CUDA Graph 后实际可用约 `10–14 GB` KV Cache），同时为 Ref 分片（~`2 GB`）和框架开销留足安全余量；
    - 相比之下，若不开 offload，训练常驻 ~`18–20 GB`（`16 GB` Actor 分片 + `2 GB` Ref）已占半张卡，vLLM 被迫压到 `0.3`（`12 GB` 总预算 − `8 GB` 权重 ≈ 仅剩 `3–4 GB` KV Cache），长序列并发会明显受限。
- **衔接点**：
  - 承接本篇 `Q6` 的三张显存账本，专门细化推理侧 KV 池配额与 Colocate Offload 之间的联动权衡。

---

### Q8：`slime` 框架中有对应参数吗？与 vLLM 的口径差异及 `verl` / `slime` 显存配置如何对照？
- **要点**：
  - **对应参数**：`slime`（推理后端为 SGLang）中对应的参数是 **`--sglang-mem-fraction-static`**，经 `slime/backends/sglang_utils/sglang_engine.py` 透传给 SGLang 的 `mem_fraction_static`。
  - **vLLM vs SGLang 显存配额的口径差异**：
    - **vLLM `gpu_memory_utilization`**：约束的是 **模型权重 + KV Cache 池 + 推理激活/CUDA Graph** 的**总上限**；
    - **SGLang `mem_fraction_static`**：只约束 **静态显存 = 模型权重 + KV Cache / 状态池** 占整卡总显存的比例，**不含**前向激活与 CUDA Graph 等动态显存（后者走剩余的 `1 - mem_fraction_static`）。因此相同数值（如都设 `0.5`）下，SGLang 实际峰值显存往往略高于 vLLM。
  - **Colocate Offload 默认行为差异**：`slime` 一旦开启 `--colocate`（见 `slime/utils/arguments.py`），自动等价于同时启用 `--offload-train` + `--offload-rollout`（除非显式 `--no-offload-train`）；而 `verl` 将 `param_offload`、`optimizer_offload` 独立暴露，可按模型大小灵活切换常驻（`RESIDENT=1`，如 0.8B）或卸载（`RESIDENT=0`，如 4B）。
- **例子**：
  - **此前 `slime` 脚本配置**：`scripts/run-qwen3.5-0.8B-if.sh` 与 `scripts/run-qwen3.5-0.8B.sh` 中均设置了 `--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.5`。
  - **`verl` (FSDP2 + vLLM) 与 `slime` (Megatron + SGLang) 显存/并行配置对照**：

| 配置项 | `verl` (FSDP2 + vLLM) | `slime` (Megatron + SGLang) |
|---|---|---|
| **推理显存上限** | `actor_rollout_ref.rollout.gpu_memory_utilization` | `--sglang-mem-fraction-static` |
| **训推共置 + Offload** | 默认 colocate；通过 `param_offload` / `optimizer_offload` 手动开关（`RESIDENT=0/1`） | 开 `--colocate` 自动等价于 `--offload-train` + `--offload-rollout` |
| **单推理副本卡数（TP）** | `rollout.tensor_model_parallel_size=1`（`GEN_TP=1`） | `--rollout-num-gpus-per-engine 1` |
| **训练动态打包预算** | `actor.use_dynamic_bsz=True` + `ppo_max_token_len_per_gpu` | `--use-dynamic-batch-size` + `--max-tokens-per-gpu` |

- **衔接点**：
  - 本节聚焦**显存配额、Offload 与动态打包参数映射**；关于两个框架的同步/异步 Trainer 调度参数对照，见同目录 `2026-12-28-slime-verl-scheduling.md` 的 `Q5`。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` 在强化学习（PPO/GRPO）训推一体架构中，权重如何从训练侧（Megatron/FSDP）同步到推理侧（SGLang/vLLM）？遇到过什么坑？**
   - **答题抓手**：绝不落盘，分桶 Resharding 对齐命名与 TP/PP 切分 → Colocate 走 CUDA IPC 零拷贝直传、分离架构走专用 NCCL 组广播 → 同步前必须 `pause` + `flush_cache` 清旧 KV → 用 `train_rollout_logprob_abs_diff`（正常 `~0.01–0.02`）与 `--check-weight-update-equal` 验证无静默错位。
2. **`[面经高频]` SGLang 的 RadixAttention 是怎么加速 RL Rollout 的？KV Cache 满载会发生什么？**
   - **答题抓手**：用基数树管理 KV Cache 自动复用共享前缀（同 prompt 采样 `n` 条回答或系统提示词只做一次 Prefill）；KV 逼近 100% 时会先排队再触发 Retract 驱逐重算导致吞吐雪崩，需控水位 `<0.85`。
3. **`[面经高频]` 为什么主流模型都用 GQA？KV Cache 显存怎么估算？GQA 对张量并行（TP）有什么约束？**
   - **答题抓手**：单 token KV（BF16）= `2 × L_layers × n_kv × d_h × 2 B`；GQA 将 `n_kv` 降到 `n_q` 的 `1/4 ~ 1/8`（如 `8 → 2` 省 75% KV Cache）；但 TP 必须整除 `n_kv`（`n_kv = 2` 不能设 `TP = 4`）。
4. **`[延伸追问]` 卡数从 4 卡扩展到 32/64 卡时，你会把 Colocate 切成分离异步架构吗？怎么权衡？**
   - **答题抓手**：4 卡下同步 Colocate 吃满全卡（切换仅占 ~14%）；到 32/64 卡大模型时，长尾 rollout 让全集群空等且 PCIe offload 耗时大增（如 9B 机器上 `offload+wake_up` 已占 36%），此时拆成训推分离 + one-step 异步（配合 `--use-rollout-logprobs` / TIS）收益远大于切换开销。
5. **`[面经高频]` 给你一个 4B/7B 模型和 4 × 48 GB（PCIe 无 NVLink）+ 360 GB 内存，如何现场估算全参 GRPO 训推一体能不能跑通？如果 OOM 按什么顺序排查与拆解？**
   - **答题抓手**：按“训练态 `18P` 静态 + 激活/大词表 logits 动态”、“推理态 `2P` 权重 + KV Cache”、“Colocate Host RAM offload”三张账本分阶段算最大值；OOM 时先定阶段（加载权重 OOM → 上 TP/ZeRO-3；前向激活/logits OOM → 开全量重计算、缩 `max-tokens-per-gpu`、配 `--log-probs-chunk-size`；反向/优化器 OOM → 开分布式优化器或升 TP）。
6. **`[面经高频]` 分布式优化器（ZeRO-1/2）与 TP 在显存切分和通信开销上有什么本质区别？在 PCIe 多卡跑 4B/7B 时怎么选？**
   - **答题抓手**：分布式优化器/ZeRO-1·2 沿 DP 切分优化器状态（`12P/N`）和梯度，通信为每步一次 Reduce-Scatter / All-Gather，对低带宽 PCIe 友好；TP 切单层矩阵乘法（权重与激活同步减半），但每层前反向都要高频 AllReduce，强依赖 NVLink。因此 PCIe 4 卡跑 4B 优先 `TP=1, DP=4 + 分布式优化器`，单卡仍爆再退到 `TP=2, DP=2`。
7. **`[延伸追问]` 为什么很多教程说混合精度静态显存是 `16P`，而实操 Megatron / `slime` 中常按 `18P` 算？GRPO 的 Ref 模型为什么不用再乘一份 `18P`？**
   - **答题抓手**：差别在梯度精度——BF16 梯度占 `2P`（`2 + 2 + 12 = 16P`），而 Megatron/slime 开启 `--accumulate-allreduce-grads-in-fp32` 时 FP32 梯度占 `4P`（`2 + 4 + 12 = 18P`）；GRPO 的 Ref 模型全程冻结只做前向算 `ref_log_probs`，无梯度和优化器状态，且在 `slime` 中按需切换加载，仅占 `2P` 权重开销。
8. **`[面经高频]` Colocate（训推共置）下，为什么不能像纯推理那样把 vLLM 的 `gpu_memory_utilization` 设到 `0.9`？配合 `offload` 与 `sleep` 显存如何交替腾挪？**
   - **答题抓手**：`gpu_memory_utilization` 按整卡总显存切静态配额；Colocate 同卡还需预留 PyTorch/CUDA Context、常驻 Ref 分片、NCCL 缓冲、显存碎片及 `update_weights` 临时通信 bucket，设 `0.9` 必炸。需用分时复用：Rollout 前把 FSDP2 参数/优化器 offload 到 Host RAM，把 vLLM 放到 `0.5~0.6`（如 4B×40GB 给 8 GB 权重 + ~12–16 GB KV Cache）；Rollout 后调 `sleep_replicas()` 释放权重与 KV Cache，再 onload 训练状态算反向传播。
9. **`[延伸追问]` vLLM 的 `gpu_memory_utilization` 与 SGLang 的 `mem_fraction_static` 口径有什么区别？为什么相同数值下 SGLang 实际峰值显存往往略高？**
   - **答题抓手**：vLLM 的 `gpu_memory_utilization` 是**权重 + KV Cache + 推理激活/CUDA Graph**的总上限；SGLang 的 `mem_fraction_static` 只框定**权重 + KV/状态池**的静态显存，不含运行时激活和 CUDA Graph（走剩余 `1 - mem_fraction_static`）。因此同设为 `0.5` 时，SGLang 静态池之后还会叠加动态显存，实测总峰值略高，Colocate 下留余量要更谨慎。
10. **`[面经高频]` 如果 `gpu_memory_utilization` 设太低导致 KV Cache 不足，推理引擎触发的 Preemption（Swap vs Recompute）是什么，对 GRPO Rollout 耗时有什么影响？**
    - **答题抓手**：PagedAttention block 耗尽时，引擎会强制抢占部分正在解码的序列释放 KV block，方式分 **Swap**（把 KV 经 PCIe 换出到 Host RAM 再换回）和 **Recompute**（直接丢弃 KV，后续重新 Prefill）。GRPO 单 prompt 采样多条长回复（如 `n=4, L=2048`），频繁抢占会造成严重的 PCIe 抖动或重复 Prefill 算力浪费，拖长长尾序列延迟并直接拉慢单步 Rollout。
