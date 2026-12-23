---
title: 大模型训练显存手算、激活值估算与分布式切分（ZeRO / Megatron）
date: 2026-12-23
category: 系统与工程
tags: [显存估算, ZeRO, Megatron, 分布式并行, Recompute, Logits分块, 后训练面试]
---

### Q1：混合精度 AdamW 的静态显存为什么是 `16 B` 或 `18 B / 参数`？开启 ZeRO-1/2/3、Megatron `--use-distributed-optimizer` 以及 TP / PP / DP / CP 后怎么手算？（含 3 道综合例题）

- **要点**：
  - **1. 静态显存的 4 块组成（参数量记为 `P`，bf16 混合精度 + AdamW）**：
    - **模型权重（Weights，bf16）**：`2 B / param`，前向与反向矩阵乘使用（算得快、省带宽）。
    - **梯度（Gradients，bf16 或 fp32）**：DeepSpeed / FSDP 默认多为 bf16（`2 B / param`）；Megatron 开启 `--accumulate-allreduce-grads-in-fp32` 时为 fp32（`4 B / param`），防止多微批次梯度累加或 AllReduce 时 bf16 下溢。
    - **主权重（Master Weights，fp32）**：`4 B / param`。学习率极小（如 `1e-6`）时直接更新 bf16 会因精度不足导致权重加不上去，必须维护 fp32 主权重更新后再 cast 回 bf16。
    - **AdamW 优化器状态（一阶动量 `m` + 二阶方差 `v`，fp32 × 2）**：`4 + 4 = 8 B / param`。
    - **合计口诀**：bf16 梯度为 `2 + 2 + 4 + 8 = 16 B / param`；fp32 梯度（如 `slime` 当前配置）为 `2 + 4 + 4 + 8 = 18 B / param`。
  - **2. 两条并行切分铁律**（记模型并行度 `M = TP × PP`，数据并行度 `D = DP`，不含 CP 时总卡数 `N = M × D`）：
    - **铁律 1（模型并行 `TP / PP`）**：将模型本身切分到多卡，**参数、梯度、优化器 3 项全都要除以 `M = TP × PP`**。（`CP` 上下文并行只切序列不切模型，默认不省静态显存。）
    - **铁律 2（数据并行 `DP` + ZeRO / 分布式优化器）**：纯 DDP 不切静态显存；开 ZeRO 后在 `DP` 维逐级切分：
      - **ZeRO-1**：只切优化器状态（`12 B`）→ 除以 `D`。
      - **ZeRO-2**：切梯度 + 优化器状态 → 除以 `D`。
      - **ZeRO-3 / FSDP (`FULL_SHARD`)**：参数 + 梯度 + 优化器全切 → 全除以 `D`。
      - **Megatron `--use-distributed-optimizer`**：把优化器（`12 B`）按 `D` 切分；但反向累加期间每卡通常仍保留完整 fp32 grad buffer（`4 B / M`），再 Reduce-Scatter 给各卡负责的优化器分片，因此**实战保守按 ZeRO-1 口径估算最稳**。
  - **3. 单卡静态显存万能公式表**（以 fp32 梯度 `18 B` 为例；若为 bf16 梯度，把公式里梯度项的 `4` 换 `2`、总系数 `18` 换 `16`）：

    | 方案 | 参数 (`2P`) | 梯度 (`4P`) | 优化器 (`12P`) | 单卡静态显存公式 |
    | :--- | :---: | :---: | :---: | :--- |
    | 纯 DDP (`TP=PP=1`) | `2P` | `4P` | `12P` | `18P` |
    | **ZeRO-1 / Megatron Dist-Opt（保守）** | `2P / M` | `4P / M` | `12P / (M × D)` | `6P / M + 12P / (M × D)` |
    | **ZeRO-2** | `2P / M` | `4P / (M × D)` | `12P / (M × D)` | `2P / M + 16P / (M × D)` |
    | **ZeRO-3 / FSDP** | `2P / (M × D)` | `4P / (M × D)` | `12P / (M × D)` | `18P / (M × D)` |

    $$\text{VRAM}_{\text{static}}^{\text{Megatron Dist-Opt}} \approx \frac{2P}{\text{TP}\cdot\text{PP}} + \frac{4P}{\text{TP}\cdot\text{PP}} + \frac{12P}{\text{TP}\cdot\text{PP}\cdot\text{DP}}$$

  - **4. 两个易混直觉**：
    - 开启分布式优化器 / ZeRO 后（不含 CP），优化器状态 `12P` 的分母永远是 `TP × PP × DP = 总卡数`；在总卡数固定时，**调大 `TP / PP` 真正省下来的是参数（`2P / M`）和梯度（`4P / M`）两块**（以及每卡激活值）。
    - **单卡装不下静态显存**：机内有 NVLink 优先加 `TP`（通常 `≤ 8`），跨机再加 `PP`；**静态够用但超长序列（32K/64K）撑爆激活**：加 `CP`（Context Parallel）切序列激活与注意力计算。

- **例子**：
  - **例题 1（基础必考）：单机 8 卡 A800（80 GB）训 Qwen-7B（DeepSpeed，bf16 梯度 `16 B`）**
    - 已知：`P = 7B`，`TP = 1, PP = 1, DP = 8`（`M = 1, D = 8`）。
    - **纯 DDP**：`7 × 16 = 112 GB/卡 > 80 GB` → 必 OOM。
    - **ZeRO-1**：参数 `14 GB` + 梯度 `14 GB` + 优化器 `84 / 8 = 10.5 GB` = **`38.5 GB/卡`**（剩 `41.5 GB`，可跑）。
    - **ZeRO-2（推荐）**：参数 `14 GB` + 梯度 `14 / 8 = 1.75 GB` + 优化器 `10.5 GB` = **`26.25 GB/卡`**（剩 `53.75 GB`，且总通信量与 DDP 一样同为 `2P`，只是把 AllReduce 换成 Reduce-Scatter + AllGather）。
    - **ZeRO-3 / FSDP**：`112 / 8 = 14 GB/卡`，显存最省，但前向和反向都要额外 AllGather 参数，总通信量涨到 `3P`；7B 在 80 GB 卡上用 ZeRO-2 已足够，不必上 ZeRO-3 牺牲速度。
  - **例题 2（项目真实场景）：单机 4 卡 RTX 4090 D（48 GB，PCIe 无 NVLink）用 Megatron 训 Qwen3.5-4B（fp32 梯度 `18 B`）**
    - 已知：由 `scripts/models/qwen3.5-4B.sh`（`L=32, H=2560, FFN=9216, V=248320`）得 `P ≈ 4.2B`，总卡数 `N = 4`，开启 `--use-distributed-optimizer`。
    - **方案 A：`TP=1, PP=1, DP=4`**（`M=1, D=4`）：参数 `8.4 GB` + fp32 grad buffer `16.8 GB` + 优化器 `50.4 / 4 = 12.6 GB` = **`37.8 GB/卡`** → 48 GB 卡仅剩 `10.2 GB` 给底噪 + 激活 + 248K 大词表 Logits，高危 OOM。
    - **方案 B：`TP=2, PP=1, DP=2`**（`M=2, D=2`）：参数 `4.2 GB` + fp32 grad buffer `8.4 GB` + 优化器 `12.6 GB`（总卡数仍为 4，优化器项不变）= **`25.2 GB/卡`** → 剩 `22.8 GB`（静态占 `52.5%`），稳跑。
    - **方案 C（无 NVLink 进阶反转）：`TP=1, PP=2, DP=2`**（`M=2, D=2`）：静态显存同样是 **`25.2 GB/卡`**；因为 4090 D 是 PCIe 无 NVLink，`TP=2` 每层都要做高频高带宽 AllReduce，而 `PP=2` 只在切分边界传点对点激活，只要 micro-batch 数量足够压低 pipeline bubble，无 NVLink 下 `PP=2` 往往比 `TP=2` 更快。
  - **例题 3（大厂压轴 3D 并行）：4 机 32 卡 H800（80 GB，机内 NVLink + 机间 IB）用 Megatron 训 72B（fp32 梯度 `18 B`）**
    - 已知：`P = 72B`，`N = 32`，开启 `--use-distributed-optimizer`。
    - **第一步定 `TP`**：吃满单机 NVLink → 设 `TP = 8`。
    - **第二步试算 `PP = 1`（`TP=8, PP=1, DP=4`，`M=8, D=4`）**：参数 `2 × 72 / 8 = 18 GB` + fp32 梯度 `4 × 72 / 8 = 36 GB` + 优化器 `12 × 72 / 32 = 27 GB` = **`81 GB/卡 > 80 GB`** → 静态已爆，必须加 `PP`。
    - **第三步改 `PP = 2`（`TP=8, PP=2, DP=2`，`M=16, D=2`）**：参数 `9 GB` + fp32 梯度 `18 GB` + 优化器 `27 GB`（总卡数仍是 32，此项不变）= **`54 GB/卡`**（占 80 GB 的 `67.5%`，留 `26 GB` 给动态显存 + 激活）→ 可稳定起训。

- **衔接点**：
  可与 `notes/系统与工程/2026-12-22-slime-distributed-and-memory-hierarchy.md` 的 `Q6`（`--colocate` 训推一体三账本：训练显存、SGLang 推理显存与 360 GB Host RAM offload）对照阅读；数据盘另需为 1 份 Megatron 续训 checkpoint 预留约 `16P` GB（4B 约 `67 GB`）。

---

### Q2：激活值显存和大词表 Logits 显存如何计算？`--log-probs-chunk-size` 用在训练还是推理？

- **要点**：
  - **1. 为什么会有激活值**：反向传播求梯度（`∂L/∂W = (∂L/∂Y)·Xᵀ`）需要前向的中间张量 `X`，前向必须先存在显存里，直到反向经过该层后释放。
  - **2. 不开重算时的激活显存（记单卡单次前向总 token 数 `T = b × s`，动态 batch 下由 `--max-tokens-per-gpu` 封顶）**：
    - 每层线性 / Attention 输入输出（RMSNorm、QKV 输入、Q/K/V、O-proj 输入，bf16 `2 B`）：约 `10TH ~ 12TH` bytes。
    - 每层 SwiGLU MLP（最大头：Norm/MLP 输入 `4TH` + Gate / Up / SiLU 三个大中间矩阵 `6 × T × H_ffn`）：以 `H_ffn ≈ 3.6H` 计，约占 `25TH` bytes。
    - **合起来单层（不含 unfused 注意力矩阵）约 `34TH ~ 38TH` bytes**；若 Attention 未用 FlashAttention（如 4090 D 回退 `unfused`），全注意力层还要额外存 `b × a × s²` 的注意力矩阵（配 `--attention-softmax-in-fp32` 约 `4~6 B / 元素`）。
    - 一般经验：不开重算时，激活显存很容易占总显存的 `30%–60%`，且随序列长度线性（unfused 注意力平方）暴涨。
  - **3. 开启 Full Recompute（`--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`）**：
    - 前向每算完 1 层就把层内中间张量全扔掉，只保留每层输入张量 `[T, H]`（bf16 `2 B`）作为 checkpoint；反向回到该层时再重算前向、算完梯度即释放（代价是训练步多约 `25%–33%` 计算耗时）。
    - 激活显存拆为两项：**常驻检查点 `L × T × H × 2` bytes** + **同一时刻 1 层的重算临时峰值**。
  - **4. 大词表 Logits 显存尖峰与 `--log-probs-chunk-size`**：
    - 最后一层 `lm_head` 把 `[T, H]` 投影到词表维得到 `[T, V]` 的 logits，再算 fp32 `log_softmax`、entropy 与反向梯度 `d_logits`。
    - **`--log-probs-chunk-size` 只在 Megatron 训练侧生效**（见 `slime/backends/megatron_utils/loss.py`：包含 Actor 前向/反向算 `log_probs`/`entropy`，以及无梯度算 `ref_log_probs` / `old_log_probs`），**SGLang 推理（rollout）不使用它**。
    - **原因**：SGLang Decode 是逐 token 生成，每步每条请求只算最后 1 个 token 的 logits（并发 64 条仅 `[64, 248320]` bf16 ≈ `32 MB`），Prefill 也只取最后一个位置采样；而 Megatron 训练把整段 `prompt + response`（`T = 4096`）一次性并行前向并求导，不切块时 fp32 中间缓冲会瞬间膨胀到多个 GB。

- **例子**：
  - **以 `Qwen3.5-4B`（`L=32, H=2560, H_ffn=9216, a=16, V=248320, T=4096, TP=1`）为例**：
    - **不开重算**：32 层线性 + SwiGLU 占 `32 × 34 × 4096 × 2560 ≈ 11.4 GB`；8 层全注意力在 4090 D 回退 `unfused`（单条 `s=4096`，fp32 softmax + bf16 权重 `6 B`）每层 `16 × 4096² × 6 B ≈ 1.6 GB`，8 层再加 `~12.8 GB` → **激活值合计 `20–25 GB`**，48 GB 卡直接炸。
    - **开启 Full Recompute（`num_layers=1`）**：
      - 常驻检查点：`32 × 4096 × 2560 × 2 B ≈ 671 MB ≈ 0.67 GB`（`TP=2` + SP 再减半到 `~0.34 GB`）。
      - 单层重算临时峰值：1 层线性+SwiGLU `0.36 GB` + 1 层 unfused 全注意力 `0.8–1.6 GB` + GDN 内核/梯度临时缓冲 → 约 `1.5–3.5 GB`。
      - **合计压到 `~2–4 GB`**。
    - **大词表 Logits（`V = 248,320`，比 Llama-2 `32,000` 大近 8 倍）**：
      - 不切块：单份 fp32 logits `4096 × 248320 × 4 B ≈ 4.07 GB`，叠加 `log_softmax` 与反向 `d_logits` 峰值约 `~8 GB`。
      - 开启 `--log-probs-chunk-size 1024`：按 token 维切 4 块，单块 fp32 仅 `1024 × 248320 × 4 B ≈ 1.02 GB`，峰值压到 `~1.5–2 GB`（调到 `512` 可再压到 `~0.8–1 GB`）。
    - **策略对比速查（4B, `T=4096, TP=1`）**：
      - 不开重算 + 不开 logits chunk：**`~28–33 GB`**
      - 只开 selective recompute + logits chunk：**`~12–14 GB`**
      - **Full recompute (`num_layers=1`) + logits chunk (`1024`)**：**`~3.5–6 GB`**

- **衔接点**：
  可与 `notes/系统与工程/2026-12-22-grpo-oom-and-flash-attention.md` 的 `Q1–Q3`（0.8B 4090 D 排障与 FlashAttention 原理）对照，补齐通用解析公式与“仅训练侧生效”的边界说明。

---

### Q3：去除静态显存后，应该给动态显存留多少空间？后训练面试中 OOM 调优优先级怎么答？

- **要点**：
  - **1. 去除静态显存后的剩余显存要同时装 4 样东西**（不能只算激活值）：
    1. **CUDA / NCCL 固定底噪**：`2–4 GB`（CUDA 上下文、NCCL 通信缓冲、算子 workspace，每卡固定扣除）。
    2. **激活值 + 单层重算峰值**：Full Recompute 下 `2–4 GB`。
    3. **大词表 Logits 与损失计算**：Qwen3.5（`V=248k`）在 `T=4096` 下，fp32 logits 本身 ~4 GB + chunked `log_softmax` 临时缓冲 1–2 GB，合计约 `5–6 GB`（32k 小词表仅 ~1 GB）。
    4. **PyTorch 显存池碎片 + RL 动态长度抖动余量**：`3–5 GB`。RL 每步响应长度动态波动，不留碎片余量容易跑到几十步遇到长样本突然 OOM。
  - **2. 经验红线（开启 Full Recompute + Logits Chunk）**：
    - 大词表（如 Qwen3.5）+ 4096 序列：**静态之外至少预留 `15–18 GB`**；小词表 / 2048 序列最低留 **`10–12 GB`**。
    - 按卡型速查表：

      | 单卡总显存 | 静态显存上限（建议） | 预留给动态 + 底噪 + 碎片 | 稳态运行预期占用 |
      | :--- | :---: | :---: | :---: |
      | **24 GB** | `≤ 12–14 GB` (~55%) | `10–12 GB` | `18–21 GB` |
      | **48 GB（如 4090 D）** | **`≤ 30–32 GB` (~65%)** | **`16–18 GB`** | **`38–43 GB`** |
      | **80 GB（如 A800/H100）** | `≤ 55–60 GB` (~72%) | `20–25 GB` | `65–72 GB` |

  - **3. 实测锚点校核（防止纸面漏项）**：
    - `Qwen3.5-0.8B` 在 4090 D 上（`TP=1`、未开分布式优化器）实测训练稳态显存 `~26 GB / 48 GB`：静态项 `0.8B × 18 B ≈ 14.4 GB`，其余 `~11.6 GB` 正是 CUDA 底噪 + 激活 + logits + 碎片；拿这套反推锚点去校核 4B 非常准确。
    - 上线前必做 2–4 步**最坏长度短测**：`nvidia-smi` 峰值距离显存上限至少留 `4–6 GB` 空余才稳。
  - **4. 面试 OOM 调优优先级（按对吞吐/算法效果伤害从小到大）**：
    1. **开 logits chunk / fused CE**（几乎零精度损失，直接省数 GB）；
    2. **降 `max_tokens_per_gpu` / `micro_batch_size`**（用梯度累积保持 `global_batch_size` 数学等价）；
    3. **开激活重算**（先 selective 重算 attention，不够再开 full）；
    4. **开 ZeRO-2 / Megatron `--use-distributed-optimizer`**；
    5. **最后再加 `TP` / `PP` / `CP`**（兼顾硬件拓扑：无 NVLink 时尽量保 `TP=1`，长序列激活爆优先加 `CP`）。

- **例子**：
  - 4090 D 上跑 4B 若用 `TP=1, DP=4`，静态显存 `37.8 GB` + 锚点动态/底噪缓冲 `~11 GB` ≈ `48.8 GB`（直接爆 48 GB）；改 `TP=2, DP=2` 后静态降为 `25.2 GB`，叠加 `~10–12 GB` 稳态落在 `~35–37 GB / 48 GB`，距离上限留足 `>10 GB` 安全裕度。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）

1. **`[面经高频]` 为什么 ZeRO-2 和 DDP 的通信量一样（都是 `2P`），而 ZeRO-3 在小 Batch 或低带宽集群下训练速度反而会明显变慢？**
   - **答题抓手**：DDP 做一次 AllReduce 梯度通信量是 `2P`；ZeRO-2 只是把 AllReduce 拆成 Reduce-Scatter 梯度（`P`）+ 更新后 AllGather 参数（`P`），总通信量仍是 `2P` 所以几乎无损。而 ZeRO-3 每层前向和反向计算前都要额外 `AllGather` 参数、算完即释放，总通信量涨到 `3P`；当 micro-batch 小（计算时间短）或机间带宽低时，通信无法被计算掩盖（Overlap），GPU 陷入等待导致 MFU 暴跌。

2. **`[面经高频]` 为什么 `TP` 通常限制在单机内（`≤ 8`），而 `PP` 可以跨机？在无 NVLink 的 4×48G 机器上 `TP=2` 与 `PP=2` 怎么取舍？**
   - **答题抓手**：`TP` 对每层 Attention 和 MLP 做行列切分，单层前后向需要做 4 次高带宽 `AllReduce`（或 `Reduce-Scatter + AllGather`），强依赖机内 NVLink，跨机走网卡会被彻底拖垮；`PP` 仅在 stage 切分点做点对点激活传输，通信量小得多，适合跨机。结合我 4×48G 4090 D（PCIe 无 NVLink、`NCCL_P2P_DISABLE=1`）的项目经验：训 0.8B 时必须保 `TP=1`；切 4B 若静态爆卡，`PP=2, DP=2` 与 `TP=2, DP=2` 静态显存同为 `25.2 GB`，只要 micro-batch 足够多压低 pipeline bubble，无 NVLink 场景下 `PP=2` 往往优于 `TP=2`。

3. **`[面经高频]` 开启 `TP` 后，LayerNorm / Dropout 等非矩阵区域的激活值会重复存储怎么解？`SP`（Sequence Parallel）与 `CP`（Context Parallel）的本质区别是什么？**
   - **答题抓手**：标准 `TP` 只切分线性层矩阵，LayerNorm / Dropout 会在每张 TP 卡上保留完整激活；Megatron 的 **`SP`** 把这些非矩阵区域的激活沿序列维切分到 `TP` 组各卡上，并用 `AllGather / Reduce-Scatter` 替代 `AllReduce`（总通信量不变，但省掉重复激活）。而 **`CP`** 是独立于 `TP` 的并行维度，针对 32K/64K 超长上下文，把**整条序列（含 Attention 计算）**切到多卡并用 Ring Attention 等方式交换 KV，专门用来把 `O(s²)` 的长序列激活与计算打散。

4. **`[面经高频]` 除了 `--log-probs-chunk-size`，工程上还有什么方法能从根源消除大词表 `[T, V]` 的 logits 显存墙？**
   - **答题抓手**：`--log-probs-chunk-size` 仍可能先物化 `[T, V]` 再按块做 `log_softmax`；更彻底的算子级方案是 **Fused Linear Cross-Entropy**（如 Liger Kernel / Cut Cross-Entropy），用 Triton/CUDA Kernel 把 `lm_head` 线性投影、`Online Softmax` 和 Cross-Entropy/梯度计算融合成单 Kernel，沿词表或 token 维流式分块累加 Log-Sum-Exp，**全程从不物化完整 `[T, V]` 张量**，可将输出层峰值显存降低 80% 以上，同时减少 HBM 反复读写，在 Qwen3.5（248K 词表）+ GRPO 多 rollout 采样场景收益极大。
