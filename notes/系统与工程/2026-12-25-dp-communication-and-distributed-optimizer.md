---
title: DP 通信原语（All-Reduce / Reduce-Scatter / All-Gather）与分布式优化器
date: 2026-12-25
category: 系统与工程
tags: [DP, All-Reduce, Reduce-Scatter, All-Gather, Ring All-Reduce, Megatron, Distributed Optimizer, ZeRO]
---

### DP 是如何实现 All-Reduce、Reduce-Scatter 和 All-Gather 通信的？

- **核心直觉（以 DP = 4 张 GPU 为例）**：
  - 把参数/梯度向量切成 4 个分片（chunk）。反向传播结束后，每张卡都算出了基于自己 mini-batch 的完整梯度：
    - GPU 0：`[a0, b0, c0, d0]`
    - GPU 1：`[a1, b1, c1, d1]`
    - GPU 2：`[a2, b2, c2, d2]`
    - GPU 3：`[a3, b3, c3, d3]`
  - 记聚合结果为 `A = a0+a1+a2+a3`、`B = b0+b1+b2+b3`、`C = c0+c1+c2+c3`、`D = d0+d1+d2+d3`（实际训练中再除以 4 取平均）。
  - 三个操作在数据层面的语义如下：

```text
1. Reduce-Scatter（聚合 + 切分）
   输入: 每卡 [a_i, b_i, c_i, d_i]
   输出: GPU0: [A]    GPU1: [B]    GPU2: [C]    GPU3: [D]
   → 每张卡只保留“属于自己的那一份”完整聚合结果

2. All-Gather（收集 + 拼接）
   输入: GPU0: [A]    GPU1: [B]    GPU2: [C]    GPU3: [D]
   输出: 每卡 [A, B, C, D]
   → 把各卡的分片收集拼接，每张卡恢复完整数据

3. All-Reduce（全聚合）
   输入: 每卡 [a_i, b_i, c_i, d_i]
   输出: 每卡 [A, B, C, D]
   → 逻辑上等价于：先 Reduce-Scatter，再 All-Gather
```

- **底层实现（经典 Ring 算法）**：
  - 把 `N` 张 GPU 连成一个环（如 `0 → 1 → 2 → 3 → 0`），每张卡只和左邻居（收）、右邻居（发）通信，避免单点带宽瓶颈。
  - **阶段 1：Ring Reduce-Scatter（需要 `N - 1 = 3` 步）**
    - 每一步每张卡向右发 1 个分片、从左收 1 个分片并做累加（`+=`）：
      - 第 1 步：GPU 0 发 `a0` 给 1，收 `d3` 累加到 `d0` → `d0+d3`；GPU 1 发 `b1` 给 2，收 `a0` 累加到 `a1` → `a0+a1`；GPU 2 发 `c2` 给 3，收 `b1` 累加到 `b2` → `b1+b2`；GPU 3 发 `d3` 给 0，收 `c2` 累加到 `c3` → `c2+c3`。
      - 第 2、3 步继续向右传递并累加。
    - 3 步结束后，每张卡各自拿到 1 个完整聚合好的分片（示意：`GPU 0: [D], GPU 1: [A], GPU 2: [B], GPU 3: [C]`）。
    - 每卡总发送量：

      $$\frac{N-1}{N} M$$

  - **阶段 2：Ring All-Gather（需要 `N - 1 = 3` 步）**
    - 每张卡沿着环把各自 finalized 的分片向右接力传递，**不再累加，直接覆盖填入对应槽位**。
    - 3 步结束后，每张卡都凑齐 `[A, B, C, D]`。
    - 每卡总发送量同样为：

      $$\frac{N-1}{N} M$$

  - **阶段 3：Ring All-Reduce = Reduce-Scatter + All-Gather**
    - 单卡总发送量（`M` 为完整梯度大小，`N` 为 DP 卡数）：

      $$2 \times \frac{N-1}{N} M \approx 2M$$

    - **核心结论**：即使卡数 `N` 从 8 扩到 1024，每张卡的总通信量几乎保持在 `2M`，不会随卡数线性增长。

- **传统 DDP vs Megatron Distributed Optimizer**：
  - 关键技巧：**把“优化器更新”插进 `Reduce-Scatter` 和 `All-Gather` 中间**。

```text
传统 DDP：
  [梯度] ──(Reduce-Scatter + All-Gather)──► [每卡完整梯度] ──► [每卡更新完整参数]
                     ▲ 打包成 All-Reduce 一次性做完

Megatron Distributed Optimizer：
  [梯度] ──(Reduce-Scatter)──► [每卡 1/N 梯度] ──► [每卡只更新 1/N 参数] ──(All-Gather)──► [每卡完整更新后参数]
                                    ▲                      ▲
                                    └──── 插入在这里 ───────┘
```

| 维度 | 传统 DDP | Megatron Distributed Optimizer |
| :--- | :--- | :--- |
| 模型参数（BF16） | 每卡完整一份（`2Φ`） | 每卡完整一份（`2Φ`） |
| 梯度 | 每卡完整一份 | 聚合后只需保留 `1/N` |
| 优化器状态（FP32 master + m + v，共 `12Φ`） | 每卡完整一份（`12Φ`） | 每卡只存 `1/N`（`12Φ / N`） |
| 优化器计算量 | 每卡重复算全部参数 | 每卡只算 `1/N`（省去冗余计算） |
| 总通信量 | `All-Reduce`（`≈ 2M`） | `Reduce-Scatter` + `All-Gather`（`≈ 2M`，几乎不增加） |

  - **工程细节（混合精度下还能更省通信）**：梯度通常在 **FP32** 下做 `Reduce-Scatter`，而优化器更新后的模型参数只需以 **BF16** 做 `All-Gather`，总通信量约 `(1 + 0.5) × M_fp32`，比纯 FP32 `All-Reduce` **反而少约 25%**。
  - **一句话本质**：DP 下每张卡拥有完整的计算模型，并不代表每张卡必须保存完整的优化器状态。

- **工程实现中的两个常见优化**：
  - **Bucket（分桶）**：不按单个小 tensor 发起通信（kernel 启动延迟高），而是把参数/梯度打包成连续大 buffer（bucket），统一做 `Reduce-Scatter` 和 `All-Gather`。
  - **通信与计算重叠（Overlap）**：
    - 反向阶段：某个 bucket 的梯度一算完，立刻在独立 CUDA Stream 上异步发起 `Reduce-Scatter`，同时继续计算前面层的梯度。
    - 前向阶段：某个 bucket 即将参与计算前，异步发起它的 `All-Gather`，掩盖通信耗时。

- **衔接点**：
  - 静态显存如何按 `16 B / 18 B / 参数` 手算及开启 Megatron `--use-distributed-optimizer` 后的公式推导，见 [大模型训练显存手算、激活值估算与分布式切分（ZeRO / Megatron）](2026-12-23-llm-training-memory-estimation-and-parallelism.md)。

- **高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）**：
  1. **`[面经高频]` 为什么有了 All-Reduce，Megatron Distributed Optimizer / ZeRO-2 还要拆成 Reduce-Scatter + All-Gather？总通信量增加了吗？**
     - **答题抓手**：`All-Reduce` 底层本来就是 `Reduce-Scatter + All-Gather`，拆开是为了把优化器状态和更新插在中间，让每卡只存并更新 `1/N` 的优化器状态；总通信量均为 `≈ 2M`，若梯度用 FP32 规约、参数用 BF16 `All-Gather`，通信量反而可降约 25%。
  2. **`[面经高频]` 请手推 Ring All-Reduce 的单卡通信量公式，并说明为什么它适合大规模集群？**
     - **答题抓手**：数据切成 `N` 块，`Reduce-Scatter` 和 `All-Gather` 各走 `N - 1` 步、每步传 `M / N`，单卡总发送量 `2 × (N - 1) / N × M ≈ 2M`；通信量上界几乎与卡数 `N` 无关，避免了 Parameter Server 的单点带宽瓶颈。
  3. **`[延伸追问]` 工程上怎么把 Reduce-Scatter 和 All-Gather 的开销隐藏起来？如果 Overlap 效果不好怎么排查？**
     - **答题抓手**：配合 Bucket 分桶降低小包延迟，并在反向算完某 bucket 梯度后异步发起 `Reduce-Scatter`、前向用前预取 `All-Gather`；排查时先看 bucket 大小是否过小/过大，以及跨机带宽（IB/RoCE）与计算耗时比值是否让通信成为瓶颈。
