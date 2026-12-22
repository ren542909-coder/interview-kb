---
title: 4090 D 训练 OOM 排障、Recompute、LogProbs 分块与 FlashAttention
date: 2026-12-22
category: 系统与工程
tags: [GRPO, OOM排障, FlashAttention, Recompute, LogProbs分块, SRAM]
---

### Q1：0.8B 模型权重仅 1.6 GB，为什么在 48 GB 4090 D 上 OOM？为什么 SGLang 推理不受影响？
- **要点**：
  - 静态显存（权重 + 梯度 + FP32 Adam ≈ 13 GB）很小，真正炸卡是**三层连锁问题叠加**：
    1. **硬件 SRAM 限制 → 回退 `unfused attention`（$O(L^2)$ 激活）**：
       - RTX 4090 D（Ada `sm_89`）单 SM 共享内存（SRAM）上限仅 **99 KB 可用（最大配置 100 KB）**，远小于 A100（164 KB）和 H100（228 KB）。
       - `Qwen3.5-0.8B` 的 `head_dim=256 > 192`，FlashAttention-2 **反向传播**需在 SRAM 同驻 `Q, K, V, O, dO, dQ, dK, dV`，99 KB 塞不下（官方仅支持 `sm_80/90/100+`）；cuDNN 9.14 `fused` 在 `sm_89 + head_dim=256 + thd` 动态打包布局下同样不支持。
       - 改 `--attention-backend auto` 后，24 层中仅 **6 层 Full Attention** 回退到数值完全等价的 `UnfusedDotProductAttention`（另 18 层 GDN 仍走 `fla`），但这 6 层注意力矩阵与 mask 显存变 $O(L^2)$。
       - **为什么 SGLang 推理不受影响**：SGLang 只做前向（无需缓存反向梯度，99 KB 放得下 `Q, K, V, O`），且走独立的前向推理后端（FlashInfer / Triton PagedAttention），Decode 时 `q_len=1` 更无此瓶颈。
    2. **大词表 `log_probs` 临时张量 + `unfused` 激活叠加 OOM（42.6 GiB）**：
       - Qwen3.5 词表 $V = 248,320$，`max_tokens_per_gpu=4096` 时单个 FP32 logits 张量就占 `4096 × 248,320 × 4B ≈ 3.79 GiB`，加 `masked_fill`/softmax 中间副本瞬间十几 GB。
       - 演进：先试 `selective recompute + --log-probs-chunk-size 1024`（`rbs=32, cg=16` 跑通，但 `cg=64` 在 GPU 3 45 GiB 处仍差 `910 MiB` OOM）→ 升级为 **`--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`** + **`--log-probs-chunk-size 1024`** 彻底拉开安全余量。
    3. **正式训练第 26 轮脏长样本绕过 Dynamic Batching（单次申请 11.89 GiB）**：
       - `--use-dynamic-batch-size --max-tokens-per-gpu 4096` 只能在样本间切分，**切不断单条超长样本**。抽查 `train.jsonl` 分位数：p50 `637`、p95 `2,099`、p99 `6,614` 字符（~1,800 tok），但 `<1%` 极端脏文档 max 达 `391,781` 字符（~10 万 tok），第 26 轮抽中后在 `unfused` 下 `get_full_mask` 单次申请 **11.89 GiB** 炸卡。
       - 最终修复：加 **`--rollout-max-prompt-len 2048`**，保证单条 `prompt + response ≤ 4096`，400 轮零 OOM（稳态 ~26 GB / 48 GB，34–38s/轮）。
- **例子（Recompute 参数机制对比）**：
  - `selective`：前向只丢显存大/计算小的 `core_attn` 激活，速度最快（训练 ~6–8s/轮），但本例显存贴近 48 GB 红线；
  - `full + uniform + num_layers=1`：全部 24 层按每 1 层做 checkpoint 块，前向只留层输入，反向逐层重算并立刻释放激活，峰值激活压到最低（训练多 ~3–4s，约 10–12s/轮）。（注：`block` 仅重算前 `num_layers` 层，不如 `uniform` 省显存）。

---

### Q2：`--log-probs-chunk-size` 与 FlashAttention 是两个维度的优化吗？为什么都是“数学等价的工程降显存”？
- **要点**：
  - **两类参数的边界**：`global_batch_size`、`max_response_len` 是**算法超参**（改了影响方差和截断）；`recompute`、`--log-probs-chunk-size` 是**数学完全等价的纯工程手段**（遇到 OOM 优先用后者保住算法超参）。
  - **两个不同维度的“分块不落表”**：
    - **FlashAttention / Recompute**：发生在 Transformer **中间层**，压的是 **序列长度 × 序列长度（$L \times L$）** 注意力矩阵；
    - **`--log-probs-chunk-size`**：发生在 **LM Head 输出后**，压的是 **Token 数 × 词表大小（$T \times V$）** 词表 logits 表。因为每个 token 的词表 `log_softmax` 互相独立、最终只留 1 个标量，设 `1024` 把 4,096 个 token 分 4 批算完即丢草稿张量，峰值 logits 显存降为 **1/4** 且数值一模一样。
- **例子**：
  - 4,096 个 token = 4,096 张 248,320 列的草稿纸；设 `--log-probs-chunk-size 1024` 后分 4 轮铺桌子，每轮抄完 1,024 个标量就扔草稿纸，桌子只需 1/4 大小。

---

### Q3：FlashAttention 要解决什么问题？是如何解决的？（含 Safe Softmax 与手算例子）
- **要点**：
  - **两大痛点**：① 标准 Attention 物化 $L \times L$ 矩阵导致显存 $O(L^2)$；② 速度受限于 **HBM（慢主显存，~1 TB/s）反复读写搬运**，算力单元空等。
  - **三大核心机制**：
    1. **Tiling（分块融合）**：把 $Q, K, V$ 切小块搬进超快片上 **SRAM（~15–20+ TB/s）**，在片上一口气完成 `QK^T → softmax → 乘 V`，全程不把 $L \times L$ 写回 HBM，显存降为 $O(L)$；
    2. **Online Softmax（在线基准修正）**：每读入新块发现更大值 $m_{\text{新}}$ 时，无需重读旧块，只需把已累加的分子 $N$ 与分母 $l$ 同乘 $e^{m_{\text{旧}} - m_{\text{新}}}$ 即可无缝统一基准，数学**完全精确等价**；
    3. **反向 Recompute**：前向只存极小 $O(L)$ 统计量 $(m, l)$，反向在 SRAM 里当场重算小块注意力，以少量重算换掉海量 HBM 读写，反而更快更省显存。
  - **Safe Softmax 为什么减最大值**：分子分母同除 $e^m$ 数值不变，但工程上直接算 $e^{100}$ 会超出 `fp16/bf16` 上限变 `inf/NaN`；减最大值后指数全 $\le 0$，值落在 `(0, 1]` 绝不溢出。
- **例子（手算 2 块 Online Softmax）**：
  - 1 个 Query 对 4 个 Key/Value，打分 `[2, 4, 1, 6]`，Value `[10, 20, 30, 40]`，标准 Safe Softmax（$m=6$）：
    $$O = \frac{e^{-4}\cdot 10 + e^{-2}\cdot 20 + e^{-5}\cdot 30 + e^{0}\cdot 40}{e^{-4} + e^{-2} + e^{-5} + e^{0}}$$
  - FlashAttention 每次只看 2 个数：
    1. **第 1 块 `[2, 4]` / `[10, 20]`**：$m_1=4$，$N_1 = e^{-2}\cdot 10 + e^{0}\cdot 20$，$l_1 = e^{-2} + e^{0}$，扔掉原块只留 $(4, l_1, N_1)$；
    2. **第 2 块 `[1, 6]` / `[30, 40]`**：新最大值 $m_2=6$，旧 $N_1, l_1$ 同乘 $e^{4-6}=e^{-2}$ 修正基准（立刻变成 $e^{-4}\cdot 10 + e^{-2}\cdot 20$ 与 $e^{-4}+e^{-2}$），再直接加上第 2 块按基准 6 算出的分子分母，相除与标准结果完全一致。
- **衔接点**：
  - 正因为 FlashAttention 反向需在 SRAM 同驻小块梯度，4090 D 99 KB SRAM 装不下 `head_dim=256`，才触发 Q1 回退 `unfused`。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` 混合精度（BF16 + AdamW）训练时显存怎么精确拆解？OOM 了你的标准排查顺序是什么？**
   - **答题抓手**：静态态共 `16 bytes/param`（BF16 权重 2B + 梯度 2B + FP32 主权重 4B + Adam m/v 8B，开启分布式优化器/ZeRO-2/3 按 DP 切分），动态大头是激活值（$L^2$ 注意力与层激活）+ 大词表 logits（$T \times V$）。排查顺序：先看报错张量形状定位是静态权重、中间层激活还是 LM Head logits → 优先上数学等价的工程降显存（Recompute、LogProbs Chunking、Distributed Optimizer）→ 查数据长度分位数排脏样本 → 最后才动算法超参。
2. **`[面经高频]` FlashAttention 为什么省显存的同时还更快？它和 Recompute 的本质共性是什么？**
   - **答题抓手**：GPU 算力远高于 HBM 带宽，Attention 是典型的 Memory-bound 算子；FlashAttention 用 SRAM Tiling + 反向重算换掉 $O(L^2)$ HBM 读写，减少的访存耗时远大于多出来的重算耗时；与普通 Activation Checkpointing 的区别在于后者牺牲 20%–30% 训练时间换显存，而 FlashAttention 在算子内部把访存也干掉了所以“既省又快”。
3. **`[延伸追问]` 遇到 OOM 为什么不直接缩小 `global_batch_size` 或砍短 `max_response_len`？**
   - **答题抓手**：两者都是算法超参——缩小 `gbs` 会加大 GRPO 梯度方差并改变每轮更新步数；砍短 `max_response_len` 会让长约束题全部截断拿 0 分触发 `zero_std` 失去学习信号。算法工程师排障的原则是用数学等价的工程优化（`full recompute` + `log_probs_chunk_size`）先保住算法设定。
