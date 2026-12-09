---
title: cuda graph的设置
date: 2026-12-09
category: 系统与工程
tags: [CUDA Graph, SGLang, 算子调度, 推理加速]
---

### Q1：CUDA Graph 是用来做什么的？为什么 offload 时要保留它？
- **要点**：
  - **核心痛点（CPU-bound）**：大模型在 Decode（逐个吐 token）阶段，每生成 1 个 token 都要跑几十层、几百个细小的 GPU 算子（Kernel）。小模型（如 0.8B）单个算子耗时极短（几微秒），正常模式下 CPU 通过 Python/PyTorch 逐条下发指令（Kernel Launch）的速度赶不上 GPU 算完的速度，GPU 大量时间在干等 CPU 派活。
  - **解决方案**：SGLang 启动时先把完整的一步前向计算流程提前跑一遍并**录制成静态图（Capture）**；真正生成时 CPU 只需发 **1 条回放指令（Replay）**，GPU 即可一口气跑完全部算子，显著加速 Decode（小模型/小 batch 通常可提速 2~5 倍）。
  - **为什么 offload 时不销毁**：录制 CUDA Graph 耗时数秒到十几秒，且绑定固定显存地址。`slime` 的 `offload` 借助 CUDA 虚拟内存机制（`torch_memory_saver`）只释放物理显存、保留虚拟地址映射不变，下次 `onload` 恢复数据后可直接复用已录好的图，避免每步重建引擎和重录开销。
- **例子**：
  `scripts/run-qwen3.5-0.8B.sh` 中通过 `--sglang-cuda-graph-max-bs 16` 开启 SGLang 的 CUDA Graph 录制与回放。
- **衔接点**：
  面试中常与 Colocate 显存分时复用一起被问到：为什么 `offload/onload` 比直接重启推理进程快。

### Q2：什么是「每个算子的顺序和显存地址」？为什么要把它们记死？
- **要点**：
  - **算子顺序**：前向生成 1 个 token 时底层串行执行的算子流水线（如 `RMSNorm → QKV 投影 → RoPE → Attention → 输出投影 → 残差相加 → MLP → ... → LM Head`）。
  - **显存地址**：每个算子读取输入张量、写入输出张量的固定显存指针。正常 PyTorch 运行时，中间张量每步动态申请/释放显存，地址不固定。
  - **为什么要记死**：GPU 本身不能做动态控制和动态内存分配。只有把算子顺序和输入/输出显存地址全部“焊死”在图里，运行时 CPU 才只需把最新输入填进预留好的固定地址并调用一次 `cudaGraphLaunch()`，让 GPU 彻底脱离 CPU 介入跑完全程。
  - **副作用**：因为张量形状（shape）和地址固定，不同 batch size 无法共用同一张图，引擎必须按档位（如 `bs = 1, 2, 4, 8, 16, 32...`）提前分别录多张图；实际并发落在档位之间时（如 `bs = 10`），自动 pad 到最接近的档位（`bs = 16`）回放。

### Q3：CUDA Graph 档位是和并发（Batch Size）相关，还是和位置数（序列长度）相关？为什么？
- **要点**：
  - **只和并发请求数（Batch Size `B`）相关，不是提前加载“多少个位置”的算子**。
  - **为什么和 `B` 强相关**：Decode 阶段无论每条请求已经生成了多少字，当前步每条请求都**只新算 1 个 token**；同时处理 `B` 条并发请求时，送入模型计算的输入张量形状为 `[B, hidden_dim]`，绝大部分算子（RMSNorm、Linear、MLP、LM Head）的中间张量大小都直接由 `B` 决定，因此必须按 `B` 分档录图。
  - **历史位置（序列长度）变化怎么处理**：历史 token 存在分页管理的 **KV Cache** 中。录图时 Attention 算子只需固定“存放每条请求当前长度与 KV 页表索引的元数据数组”的显存地址；运行时更新该数组里的数值，Attention kernel 会在 GPU 内部动态读取对应长度的历史 KV，因此生成到第 50 个位置还是第 2000 个位置，用的都是同一张图。
- **例子**：
  - `B = 16` 时中间张量形状为 `[16, 1024]`，`B = 32` 时为 `[32, 1024]`，大小不同，需录不同档位的图；
  - 区分两个参数：`--sglang-cuda-graph-max-bs` 管并发条数 `B`，`--rollout-max-response-len` 管最大生成长度（主要消耗 KV Cache）。

### Q4：生成时如何确定 `--sglang-cuda-graph-max-bs` 设多少？能否先小样本测试观察最大值再调？
- **要点**：
  - **可以，且是规范的工程调优流程**：先跑小步数测试观察单卡实际并发峰值（SGLang 日志中的 `running-req`），正式运行前把 `cuda-graph-max-bs` 设为**刚好 ≥ 观测到的最大并发**即可。
  - **三个实操注意点**：
    1. 小样本测试时**不要缩小** `rollout-batch-size`、`n-samples-per-prompt` 和 `rollout-max-response-len`，只减少总步数（如跑 2~3 个 step），才能测出和正式训练一致的真实并发峰值；
    2. 不要盲目设得远大于实际最大并发（例如并发最多 32 却设 256），不会更快，反而白白增加启动录图耗时和常驻静态显存；
    3. 该参数是纯推理加速开关，**不影响模型采样分布与算法对比公平性**，调大后跑 1 个 step 确认不 OOM 即可。
- **例子**：
  - 单卡理论并发估算：`(rollout_batch_size × n_samples_per_prompt) / SGLang 引擎数`。
  - 以 4 卡 `Qwen3.5-0.8B` 为例：`32 × 4 / 4 = 32` 条/卡，原脚本设为 `16` 偏保守；在 32 GB 显存下调至 `32`（或 `48/64`）可 100% 命中 CUDA Graph 加速，不退回普通 eager 模式。
