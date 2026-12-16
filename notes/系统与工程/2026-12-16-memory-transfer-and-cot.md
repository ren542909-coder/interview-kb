---
title: 传输
date: 2026-12-16
category: 系统与工程
tags: [GRPO, CoT, 显存管理, GPU存储层级, PCIe与NVLink]
---

### Q1：多约束指令遵循 GRPO 中有无 CoT 的影响？结合 4×4090 D（48 GB）与 360 GB 内存是否建议开启？
- **要点**：
  - **无 CoT（`enable_thinking: false`）的瓶颈**：0.8B 只能在单次前向中“盲写”，无法边写边校验，导致需要规划/精确计数的约束（`count:word_count_range`、`sentence:keyword`、`format:sub-bullets`、`words:consonants` 等）大面积卡在 `0%–9%`。
  - **开启 CoT（`enable_thinking: true`）的收益与代价**：`<think>...</think>` 草稿纸可明显提升结构规划、句级定位和粗略词数控制（`if_multi_constraint.py` 已内置 `_strip_think_tags()` 只对正文打分）；但思考链容易拉长到 1,000–3,000+ tokens，若仍限 2048 会因未闭合截断直接判 0 分，且生成上限提到 3072–4096 后单轮耗时与费用约翻倍（~44s → ~75–95s）。
  - **硬件评估与建议**：360 GB Host RAM 与 48 GB/卡显存完全扛得住（推荐 `prompt≤1024 + response≤3072` 使总长仍 `≤4096`，避免 `unfused` attention $O(L^2)$ mask 暴涨）。建议先花 ~2 分钟跑一次 Baseline 开 CoT 的 300 题纯评测，确认基线是否涨分且未闭合截断率 `<25%`，再决定是否开 CoT 训 GRPO。
- **例子**：
  Run 2（无 CoT）峰值 `step_199` 在正常长度（中位 334 tokens）下达到 22.00%，但 `words:consonants` 15 题全错（13 题撞 2048 截断）、`count:word_count_range` 10/11 错。

### Q2：4 卡 colocate 模式下，GPU 显存和主机内存里分别存储什么？
- **要点**：
  - **GPU 显存（48 GB/卡，随阶段动态切换）**：
    - **推理阶段（SGLang 在 GPU）**：0.8B bf16 权重（~1.6 GB）+ 静态预分配的 KV Cache 与 Qwen3.5 GDN/Mamba 状态池（`mem_fraction_static=0.5`，~22 GB）+ Decode CUDA Graph 缓存（`max_bs=72`，~0.43 GB）+ 临时前向缓冲。
    - **训练阶段（Megatron 在 GPU）**：Actor bf16 权重 + FP32 主权重 + FP32 梯度 + Adam 优化器状态（DP=4 切分）+ Ref 模型权重（~1.6 GB）+ 前/反向激活值与 6 层 `unfused` attention mask + 分块词表 logits（`log-probs-chunk-size=1024`，~1 GB）。
  - **Host RAM（360 GB）**：
    - Colocate `sleep` 时从 4 张 GPU 卸载出来的 Megatron 权重与 Adam 优化器状态；
    - Ray Object Store（在 `RolloutManager` 与 4 个训练进程间传递 rollout 样本、token ID、log_probs、reward）；
    - 训练集、规则校验器（`IFBench` / `open-instruct` / `nltk_data`）及 Checkpoint/HF 导出缓冲。

### Q3：Baseline 开 CoT 纯评测需要开 4 张卡吗？
- **要点**：
  - **不需要，1 张卡（24 GB 或 48 GB）就完全够用**。0.8B 权重仅 ~1.6 GB，即使 `max_response_len=4096` 单卡跑 300 题也毫无显存压力。
  - **耗时与成本对比**：1 卡约 4–6 分钟（~￥0.2–0.3）；4 卡约 1.5–2.5 分钟（~￥0.4）。若当前 4 卡实例已开机，直接顺手跑 2 分钟最省事；若单独开机纯评测，单卡即可。

### Q4：HBM、SRAM 和 Host RAM 的关系是什么？训练与推理中数据如何在三者间流动，各自受什么限制？
- **要点**：
  - **三级存储金字塔（从快到慢、从小到大）**：
    - **SRAM（片上 Shared Memory/寄存器）**：GPU SM 内部，KB–MB 级（4090 D 每 SM 仅 100 KB），~20+ TB/s，算子计算时的工作台。
    - **HBM / GDDR（GPU 显存，48 GB）**：显卡板片外，~1–3 TB/s（4090 D 为 GDDR6X ~1 TB/s），存放正在用的权重、KV Cache、激活与优化器。
    - **Host RAM（CPU 内存，360 GB）**：主板 CPU 旁，隔着 PCIe 连 GPU（~32–64 GB/s），存放数据集、Ray 进程和 colocate 卸载状态。
  - **单轮 GRPO 四阶段流动与物理瓶颈**：
    1. **Prefill（显存 ↔ SRAM）**：整段 prompt 并行算矩阵乘产出初始 KV → **受 GPU 算力（FLOPS）限制**。
    2. **Decode（显存 ↔ SRAM 反复搬运）**：每生成 1 token 都要把整套权重和历史 KV 搬进 SRAM → **受显存带宽限制**（增大并发 `rbs=64` + `CUDA Graph` 可显著提速）。
    3. **Colocate 切换（Host RAM ↔ 显存）**：`wake_up`（~1.6s）和 `sleep`（~3.3s）通过 PCIe 来回拷贝权重与优化器 → **受 PCIe 带宽限制**。
    4. **Megatron 前/反向与更新（显存 ↔ SRAM + 卡间同步）**：前向受 **SRAM 与显存容量**限制（开 `full recompute` 用 ~30% 算力换显存、`log-probs-chunk-size=1024` 切大词表）；4 卡梯度 AllReduce 受卡间互联限制；`update_weights` 通过显存内 CUDA IPC 同步 1.6 GB bf16 权重给 SGLang 仅需 ~0.47s。
- **例子**：
  - 4090 D（`sm_89`）每 SM 仅 **100 KB SRAM**（A100 164 KB、H100 228 KB），装不下 Qwen3.5 `head_dim=256` 的 FlashAttention-2 反向分块，被迫退回 `unfused` attention；遇到 4 万 token 脏 prompt 时，单条 $O(L^2)$ mask 在显存申请 11.89 GB 直接 OOM。
  - 每轮 `sleep (~3.3s) + wake_up (~1.6s)` 约 5 秒固定开销，就是 PCIe 在显存与 Host RAM 间搬运权重的物理时间。

### Q5：PCIe 和 NVLink 的区别是什么？之前使用的 4 张显卡是哪一种？
- **要点**：
  - **PCIe**：主板通用总线，卡间通信常需经 PCIe Switch 甚至绕道 CPU/NUMA，PCIe 4.0 x16 双向约 64 GB/s（跨 NUMA 实测常仅 10–25 GB/s），延迟较高；适合 **DP（数据并行）**，不适合高频 AllReduce 的多卡 TP。
  - **NVLink**：NVIDIA 专用 GPU 间高速直连通道，绕过 CPU/PCIe，A100 双向 600 GB/s、H100 双向 900 GB/s（为 PCIe 的 10–15 倍），极低延迟；适合大模型 **TP/EP**。
  - **本机硬件**：392 机与 425 机的 4 × RTX 4090 D（48 GB）均为**纯 PCIe，无 NVLink**（RTX 40 系硬件已取消 NVLink）。
- **例子**：
  392 机实测 `nvidia-smi topo -m` 显示 `GPU0↔1 / GPU2↔3` 为 `NODE`、跨组为 `SYS`，且需设 `NCCL_P2P_DISABLE=1`，因此推理必须用 `--rollout-num-gpus-per-engine 1`（4 个独立 1 卡 DP 引擎），不能用 2/4 卡 TP。
