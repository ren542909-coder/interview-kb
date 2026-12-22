---
title: CUDA Graph 推理加速原理、分档机制与 SGLang 调优
date: 2026-12-22
category: 系统与工程
tags: [CUDA Graph, SGLang, 算子调度, Decode加速, 推理优化]
---

### Q1：CUDA Graph 解决什么痛点？对单个输入 token 到底做了什么？为什么 `offload` 时要保留它？
- **要点**：
  - **痛点（CPU Launch Bound）**：Decode 每生成 1 个 token 要穿过几十层约 **300 个小算子**。Python/PyTorch 在 CPU 逐条发射每条算子需 `5–15 μs`；小模型（如 0.8B 在 4090 D 上）单个算子仅算 `~2 μs`，GPU 吃空队列的速度远快于 CPU 派活速度，导致 GPU 大量干等。
  - **核心机制**：**不改变任何数学计算**，启动时将 300 个算子的调用顺序与显存地址提前录成静态图（Capture）；生成每个 token 时 CPU 只发 **1 条 `cudaGraphLaunch()` 回放指令**（~5 μs），GPU 一口气连续跑完全部算子，小模型/小 batch 通常提速 **2–5×**。
  - **为什么 `offload` 时不销毁**：录图耗数秒到十几秒且绑定固定地址。`slime` 借助 CUDA 虚拟内存（`torch_memory_saver`）在 `offload` 时只释放物理显存、保持虚拟地址映射不变，下次 `onload` 直接复用已录好的图，远快于重启引擎。

---

### Q2：什么是“算子顺序和显存地址记死”？为什么档位只和并发（Batch Size `B`）相关，而和序列长度无关？
- **要点**：
  - **记死的原因**：GPU 不能做动态控制流与动态显存分配，必须把流水线顺序（`RMSNorm → QKV → RoPE → Attention → O_proj → MLP → LM Head`）和所有输入/输出张量指针固定在图里。
  - **为何只按 Batch Size `B` 分档**：Decode 每步每条请求恒定只进 **1 个新 token（`q_len=1`）**，输入形状恒为 `[B, hidden_dim]`，95% 算子（Norm/Linear/MLP/LM Head）的张量形状仅由 `B` 决定。因此引擎按 `B = 1, 2, 4, 8, 16, ..., max_bs` 预录档位；实际并发落入档位之间（如 `B=10`）则自动 pad 到最近大档（`16`）回放再丢弃假请求；**并发超最大档位则被迫退回 eager mode（`cuda graph: False`）**。
  - **历史长度（序列位置）变化怎么复用同一张图**：历史 token 存在分页 KV Cache 中；录图时只固定元数据数组 `positions[B]`、`seq_lens[B]` 和 KV 页表指针的显存地址（几 KB），运行时原地覆盖数值，Attention Kernel（FlashInfer / PagedAttention）在 GPU 内部按 `seq_lens[i]` 动态循环读历史 KV，外层图结构纹丝不动。
- **例子**：
  - `B=16` 张量形状 `[16, 1024]` vs `B=32` 形状 `[32, 1024]`，需录不同档位；但某请求生成到第 50 位还是第 2,000 位用的是**同一张图**。
  - 区分两参数：`--sglang-cuda-graph-max-bs-decode`（旧名 `--sglang-cuda-graph-max-bs`）管并发 `B`；`--rollout-max-response-len` 管最大生成长度（消耗 KV Cache）。

---

### Q3：CUDA Graph 是只有显存宽裕才开吗？如何规范确定 `max_bs` 上限？
- **要点**：
  - **显存权衡**：**默认几乎都要开**，只按显存余量控制 `max_bs` 上限。CUDA Graph 不复制模型权重，只占激活缓存（几百 MB 到 1–3 GB，从 KV 预算扣除）：显存宽裕设到略大于峰值并发；显存紧时调小 `max_bs`（如 16/32）而非关闭；仅极端缺显存或查底层 bug 才用 `--sglang-disable-cuda-graph`。
  - **规范调优流程（小样本测峰值）**：
    1. 保持正式训练的 `rbs`、`n_samples`、`max_response_len` 不变，只缩减总步数（跑 2–3 步）观测日志 `Decode batch` 峰值 `#running-req`（理论估算 `(rbs × n) / 引擎数`）；
    2. 将 `max_bs` 设为**刚好 `≥` 实测峰值**（不要盲目设 256，徒增录图时间和静态显存）；
    3. 纯推理加速开关，**不影响采样分布与算法对比公平性**。
- **例子**：
  - `4×4090 D` 跑 `Qwen3.5-0.8B`：`max_bs=16` 占 **0.18 GB**，但单卡并发 32/64 致 ~35% 回退 `cuda graph: False`；调至 `--sglang-cuda-graph-max-bs-decode 72` 仅占 **0.43 GB**（多 0.25 GB、capture 仅 2.2s），实现 100% 命中，单轮生成提速 **15%–25%**（配合 `rbs 32→64` 单卡吞吐从 944 提至 1,580 tok/s）。
  - 另见 `Qwen3.5-9B` 在 `4×RTX PRO 6000` 复盘：`max_bs 16→64` 使 rollout 吞吐提升 **+15.8%**（`2,201 → 2,549 tok/s`）。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` Decode 阶段为什么特别依赖 CUDA Graph？Prefill 阶段为什么通常不用 CUDA Graph？**
   - **答题抓手**：Decode 每步 `q_len=1` 计算极轻，受 CPU Kernel Launch 延迟与显存带宽瓶颈，CUDA Graph 把几百次发射压成 1 次收益极大；Prefill 一次算整段长 prompt（几百到几千 token），单算子耗时达毫秒级、完全 Compute-bound（CPU 发射延迟占比可忽略），且输入总 token 数变化范围太大难以枚举录图。
2. **`[延伸追问]` 在 Colocate 模式下频繁 `offload / onload`，为什么 SGLang 不用每轮重新录 CUDA Graph？**
   - **答题抓手**：依赖 CUDA 虚拟内存管理（`torch_memory_saver`），`sleep/offload` 时只解绑底层物理页把显存还给 Megatron，保留虚拟地址空间不变；`wake_up` 时重新映射物理页，图里焊死的虚拟地址依然合法，直接省掉每轮数秒到十几秒的重录开销。
3. **`[延伸追问]` 实验里发现 `cuda graph: False`，怎么快速定位原因并选定 `max_bs`？**
   - **答题抓手**：先对照 `Decode batch` 里的 `#running-req` 与 `--sglang-cuda-graph-max-bs-decode`，超过上限就会回退 eager；按 `(rbs × n) / 引擎数` + Eval 峰值（实测 64 / 75）设为 `72`，只多占 0.25 GB 显存就换来 15%–25% rollout 提速。
