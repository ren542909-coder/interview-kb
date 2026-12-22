---
title: LoRA 和 MoE 的原理与区别
date: 2026-12-22
category: LLM
tags: [LoRA, MoE, 反向传播, 显存分析, Adam]
---

### Q1：LoRA 和 MoE 分别解决什么问题？都解决了显存问题吗？

**要点**

- **LoRA（Low-Rank Adaptation）** 冻结原始权重，只训练低秩矩阵。它主要节省微调时的参数梯度和优化器状态显存。
- **MoE（Mixture of Experts）** 让每个 token 只经过部分专家。在总参数量相同的条件下，它可以降低每个 token 的计算量，但仍需存储所有专家的权重。

| 对比维度 | LoRA | 稀疏 MoE（与同总参数量的 Dense 模型比较） |
|---|---|---|
| 技术类型 | 参数高效微调方法 | 模型架构 |
| 核心机制 | 低秩更新 | 稀疏激活 |
| 可训练参数量 | 大幅减少 | 全参数训练时通常不减少 |
| 权重显存 | 保留原始权重，另加少量适配器参数 | 同精度下基本不变 |
| 梯度和优化器状态显存 | 大幅减少 | 全参数训练时通常不减少 |
| 训练计算量 | 省去冻结权重的参数梯度计算 | 减少每个 token 的专家计算 |
| 推理计算量 | 合并权重后基本不变 | 减少每个 token 的专家计算 |

**记忆方式**　LoRA 少更新参数，MoE 少激活专家，量化（Quantization）用更少的比特存储每个权重。三者可以组合使用。

### Q2：LoRA 是如何减少可训练参数量的？

**要点**　全参数微调直接更新 W。LoRA 保留 W，用两个低秩矩阵 A 和 B 表达权重变化量。以下采用列向量约定，省略偏置和 LoRA 缩放系数。

```text
原始线性层    Y = WX
权重变化量    ΔW = BA
LoRA 前向     Y = (W + BA)X = WX + B(AX)

        ┌── W（冻结）─────────────┐
X ──────┤                         + ──→ Y
        └── A（可训练）→ B（可训练）┘
```

**例子**　输入和输出维度都是 4096，取 rank = 8。A 先把输入从 4096 维投影到 8 维，B 再映射回 4096 维，因此两条分支的输出可以相加。

| 矩阵 | 形状 | 参数量 | LoRA 微调时更新 |
|---|---|---:|---|
| W | 4096 × 4096 | 16,777,216 | 否 |
| A | 8 × 4096 | 32,768 | 是 |
| B | 4096 × 8 | 32,768 | 是 |

可训练参数量占原矩阵参数量的比例为 `(8 × 4096 + 4096 × 8) / 4096² = 1/256 ≈ 0.39%`。原矩阵依然参与计算。

### Q3：为什么 LoRA 不需要存储原始参数的梯度、一阶动量和二阶动量？

**要点**　这三项都服务于参数更新。以 Adam 为例，每一步先计算当前梯度，再结合历史梯度决定如何更新参数。

```text
参数梯度    gₜ = ∂L/∂W
一阶矩      mₜ = β₁mₜ₋₁ + (1 − β₁)gₜ
二阶矩      vₜ = β₂vₜ₋₁ + (1 − β₂)gₜ²
参数更新    Wₜ = Wₜ₋₁ − η m̂ₜ / (√v̂ₜ + ε)
```

- 一阶矩记录梯度的指数移动平均，帮助确定更新方向。
- 二阶矩记录梯度平方的指数移动平均，用于调整各参数的更新幅度。带帽符号表示经过偏差修正。
- 梯度通常只需保留到本次更新完成。两个矩需要跨训练步保存，供下一步继续使用。

**例子**　假设某个参数的梯度是 0.2，初始两个矩均为 0，取 β₁ = 0.9、β₂ = 0.999。第一步得到 `m₁ = 0.02`、`v₁ = 0.00004`。如果这个参数从一开始就被冻结，Adam 不会更新它，也就无需为它记录这两个值。

| 存储内容 | 冻结的 W | 可训练的 A、B |
|---|---|---|
| 参数本身 | 保留 | 保留 |
| 参数梯度 | 无需分配 | 需要 |
| 一阶矩和二阶矩 | 无需分配 | 需要 |

**PyTorch 示例**

```python
import torch

W = torch.randn(4, 4, requires_grad=False)
A = torch.nn.Parameter(torch.randn(2, 4))
B = torch.nn.Parameter(torch.randn(4, 2))
X = torch.randn(4, 1, requires_grad=True)
optimizer = torch.optim.Adam([A, B], lr=1e-4)

Y = W @ X + B @ (A @ X)
loss = Y.sum()
loss.backward()

print(W.grad)                  # None
print(A.grad.shape, B.grad.shape)  # [2, 4] 和 [4, 2]
print(X.grad.shape)            # [4, 1]，梯度仍能传给前面的层

optimizer.step()
print(W in optimizer.state)    # False
print(optimizer.state[A]["exp_avg"])     # 一阶矩
print(optimizer.state[A]["exp_avg_sq"])  # 二阶矩
```

这里有两个分别起作用的设置。冻结 W 让自动微分跳过 W 的参数梯度，优化器只接收 A、B 让 Adam 仅为它们维护状态。

### Q4：LoRA 具体能够节省多少训练显存？

**要点**　训练显存可以按用途拆分。

```text
M_train = M_weights + M_gradients + M_optimizer + M_activations + M_other
训练显存 = 权重 + 参数梯度 + 优化器状态 + 中间激活值 + 其他开销
```

**例子**　沿用 Q2 的单个线性层。假设权重和梯度使用 BF16，各占 2 Bytes，Adam 的两个矩使用 FP32，各占 4 Bytes。每个可训练参数合计占 12 Bytes，冻结参数只保留 2 Bytes 权重。暂不计 FP32 主权重、激活值、临时张量和分布式切分。

| 显存组成 | 全参数微调 | LoRA |
|---|---:|---:|
| 原始模型权重 | 32 MiB | 32 MiB |
| 原始参数梯度 | 32 MiB | 0 |
| 原始一阶矩 | 64 MiB | 0 |
| 原始二阶矩 | 64 MiB | 0 |
| LoRA 权重 | 0 | 0.125 MiB |
| LoRA 梯度 | 0 | 0.125 MiB |
| LoRA 一阶矩 | 0 | 0.25 MiB |
| LoRA 二阶矩 | 0 | 0.25 MiB |
| **合计** | **192 MiB** | **32.75 MiB** |

```text
全参数微调    16,777,216 × 12 Bytes = 192 MiB
LoRA          16,777,216 × 2 + 65,536 × 12 Bytes = 32.75 MiB
降低比例      (192 − 32.75) / 192 ≈ 82.94%
```

**82.94% 只适用于这个例子的参数相关显存。** 实际训练仍需保存部分中间激活值。序列很长时，激活值可能占用大量空间，因此不能用这个比例直接推算整机峰值显存。

### Q5：为什么 LoRA 冻结了绝大部分参数，计算量却只能部分减少？

**要点**　反向传播要分别回答两个问题。当前层的权重应该怎样变化？前一层的输出应该怎样变化？冻结 W 可以省去第一个问题的计算。如果前面还有可训练层，第二个问题仍需回答。

对线性层 Y = WX，记上游传来的梯度为 G = ∂L/∂Y。

```text
前向传播       X ─────→ W ─────→ Y ─────→ Loss
反向传播      dX ←───── W ←───── G ←───── Loss
                       ↓
                      dW

参数梯度    ∂L/∂W = GXᵀ     用于更新 W
输入梯度    ∂L/∂X = WᵀG     用于向前面的层传递梯度
```

**例子**　假设三层网络都添加了 LoRA。

```text
前向       输入 → 第 1 层 → 第 2 层 → 第 3 层 → Loss
反向              第 1 层 ← 第 2 层 ← 第 3 层 ← Loss
                    ↓         ↓         ↓
                  A₁、B₁    A₂、B₂    A₃、B₃
```

第 3 层的输入是第 2 层的输出。要更新第 2 层的 A₂、B₂，就需要知道第 3 层的输入如何影响损失。对 LoRA 的两条分支分别求导可得：

```text
Y = WX + B(AX)
∂L/∂X = WᵀG + AᵀBᵀG
         ↑       ↑
       原始分支  LoRA 分支
```

只保留 LoRA 分支会漏掉 WᵀG，传回第 2 层的梯度就不完整。这也解释了 Q3 中为什么 W.grad 为 None，X.grad 仍然有值。

假设一次原始大矩阵乘法的计算量为 F。

| 操作 | 全参数微调 | LoRA |
|---|---:|---:|
| 前向计算 WX | F | F |
| 原始权重分支计算输入梯度 | F | F |
| 计算 W 的参数梯度 | F | 0 |
| LoRA 分支前向和反向 | 0 | 少量额外计算 |
| **合计** | **3F** | **约 2F** |

忽略低秩分支开销，节省比例为 `(3F − 2F) / 3F ≈ 33.3%`。如果某层之前没有任何需要梯度的输入或参数，该层也可能省去输入梯度计算。

| 同一示例中的指标 | 降低比例 |
|---|---:|
| 可训练参数量、梯度显存、Adam 状态显存 | 99.61% |
| 参数相关总显存 | 82.94% |
| 需要向前层传递梯度的线性层矩阵乘法计算量 | 约 33% |

上述比例的分母各不相同。整模型还包含注意力、归一化等运算，GRPO 还有 rollout 生成等阶段，实际加速幅度需要测量。

### Q6：MoE 如何减少计算量？为什么不能同样减少显存？

**要点**　Dense 模型的每个 token 都要经过完整的 FFN。稀疏 MoE 把 FFN 换成多个专家网络（Experts），由路由器（Router）为每个 token 选择部分专家。

**例子**　假设共有 8 个专家，Top-K = 2，当前 token 只经过 Expert 2 和 Expert 5。

```text
              Token
                ↓
              Router
         ┌──────┴──────┐
         ↓             ↓
      Expert 2      Expert 5
         └──────┬──────┘
                ↓
             加权求和
                ↓
              Output
```

假设共享参数为 2B，每个专家为 1B。忽略路由开销，总参数量为 `2B + 8 × 1B = 10B`，每个 token 激活的参数量为 `2B + 2 × 1B = 4B`。这里 B 表示十亿个参数。

| 指标 | Dense 4B | Dense 10B | MoE 10B-A4B |
|---|---:|---:|---:|
| 总参数量 | 4B | 10B | 10B |
| 每个 token 激活参数量 | 4B | 10B | 4B |
| BF16 权重存储量 | 8 GB | 20 GB | 20 GB |
| 参数矩阵乘法计算量粗估 | 4 份 | 10 份 | 4 份 |

**为什么仍然要保存全部专家？** 不同 token 可能选择不同专家。一个 batch 中只需四个 token 就可能覆盖八个专家。

```text
Token 1 → Expert 1、Expert 3
Token 2 → Expert 2、Expert 5
Token 3 → Expert 4、Expert 7
Token 4 → Expert 6、Expert 8
```

全参数训练通常还需为所有专家维护优化器状态。专家并行可以把权重分散到多张 GPU 上，降低单卡占用，但跨卡分发和收集 token 会产生 All-to-All 通信。专家负载不均也会拖慢计算，所以计算量降低不保证运行时间同比例缩短。

### Q7：MoE 模型会使用 LoRA 吗？这两种技术分别用在模型的什么位置？

**要点**　MoE 模型可以用 LoRA 微调，也可以全参数训练。MoE 决定一个 token 经过哪些专家，LoRA 决定哪些权重通过低秩矩阵学习更新。

#### 1. 标准 Transformer 的模型结构

下面用一个带门控 FFN 的 Dense Transformer Block 举例。图中列出子模块，残差连接简写为残差相加。

```text
          输入
           ↓
        RMSNorm
           ↓
     Self-Attention
     ├── q_proj
     ├── k_proj
     ├── v_proj
     └── o_proj
           ↓
        残差相加
           ↓
        RMSNorm
           ↓
          FFN
     ├── gate_proj
     ├── up_proj
     └── down_proj
           ↓
        残差相加
           ↓
          输出
```

#### 2. MoE 通常替换 FFN

Attention 可以保持不变。原来的单个 FFN 换成一个 Router 和多个 Expert，Router 根据 token 的隐藏状态选择 Top-K 个专家。图中列出所有候选专家，实际只执行选中的分支。

```text
               输入
                ↓
             RMSNorm
                ↓
          Self-Attention
                ↓
             残差相加
                ↓
             RMSNorm
                ↓
              Router
      ┌─────────┼──────────┐
      ↓         ↓          ↓
   Expert 1  Expert 2 … Expert 8
     FFN       FFN        FFN
      └─────────┼──────────┘
                ↓
             加权求和
                ↓
             残差相加
                ↓
               输出

Expert
├── gate_proj
├── up_proj
└── down_proj
```

组合公式为 `Y = Σᵢ∈TopK(G(X)) gᵢ(X) Eᵢ(X)`。G(X) 是路由分数，gᵢ(X) 是选中专家的组合权重，Eᵢ(X) 是专家输出。Router 负责选择专家，专家内部的 gate_proj 负责 FFN 的门控运算，两者作用不同。

#### 3. LoRA 通常加在线性层内部

以 Attention 的 q_proj 为例，原始计算为 `Q = W_q X`，添加 LoRA 后变为 `Q = W_q X + B_q A_q X`。

```text
        ┌── W_q（冻结）─────────────┐
X ──────┤                           + ──→ Q
        └── A_q → B_q（可训练）─────┘
```

| 模块 | 可选的 LoRA 目标 |
|---|---|
| Attention | q_proj、k_proj、v_proj、o_proj |
| Dense FFN | gate_proj、up_proj、down_proj |
| MoE Expert | 各专家内部的投影矩阵 |
| MoE Router | 路由权重矩阵，可选 |

具体目标取决于微调方案、模型实现和框架支持情况。

#### 4. MoE 和 LoRA 同时使用时的模型结构

假设冻结原始模型和 Router，为 Attention 和每个专家添加独立的 LoRA 参数。

```text
                    输入
                     ↓
                  RMSNorm
                     ↓
              Self-Attention
              ├── q_proj + LoRA
              ├── k_proj + LoRA
              ├── v_proj + LoRA
              └── o_proj + LoRA
                     ↓
                  残差相加
                     ↓
                  RMSNorm
                     ↓
                Router（冻结）
                     │
       ┌─────────────┼─────────────┐
       ↓             ↓             ↓
    Expert 1      Expert 2      Expert 3
   ┌─────────┐   ┌─────────┐   ┌─────────┐
   │gate+LoRA│   │gate+LoRA│   │gate+LoRA│
   │ up+LoRA │   │ up+LoRA │   │ up+LoRA │
   │down+LoRA│   │down+LoRA│   │down+LoRA│
   └─────────┘   └─────────┘   └─────────┘
       └─────────────┼─────────────┘
                     ↓
                  加权求和
                     ↓
                  残差相加
                     ↓
                    输出
```

**例子**　3 个专家，Top-K = 2，当前 token 被分配给 Expert 1 和 Expert 3。

```text
                 Token
                   ↓
                 Router
      ┌────────────┼────────────┐
      ↓            ×            ↓
   Expert 1     Expert 2     Expert 3
    W + LoRA     未激活       W + LoRA
      └────────────┬────────────┘
                   ↓
                加权求和
                   ↓
                  输出
```

| 模块 | 参与当前 token 的前向计算 | 为当前 token 计算参数梯度 |
|---|---|---|
| Attention 原始权重 | 是 | 否 |
| Attention LoRA | 是 | 是 |
| Router 原始权重 | 是 | 否 |
| Expert 1 原始权重 | 是 | 否 |
| Expert 1 LoRA | 是 | 是 |
| Expert 2 原始权重 | 否 | 否 |
| Expert 2 LoRA | 否 | 否 |
| Expert 3 原始权重 | 是 | 否 |
| Expert 3 LoRA | 是 | 是 |

MoE 让这个 token 跳过 Expert 2。LoRA 让 Expert 1 和 3 的原始权重免去参数梯度和优化器状态。其他 token 仍可能激活 Expert 2 并更新它的 LoRA 参数。

#### 5. MoE 模型一定会使用 LoRA 吗？

| 训练方案 | MoE | LoRA |
|---|---|---|
| Dense 模型全参数微调 | 否 | 否 |
| Dense 模型 LoRA 微调 | 否 | 是 |
| MoE 模型预训练 | 是 | 通常不用 |
| MoE 模型全参数 SFT | 是 | 否 |
| MoE 模型 LoRA SFT | 是 | 是 |
| MoE 模型全参数 GRPO | 是 | 否 |
| MoE 模型 LoRA GRPO | 是 | 是 |

**总结**　判断一个 token 经过哪些专家，查看 Router 的选择。判断哪些参数会更新，查看哪些参数开启了梯度计算并交给优化器管理。

---

### 高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）
1. **`[面经高频]` LoRA 为什么把 $A$ 高斯初始化、$B$ 全零初始化？如果反过来或者都初始化为 0 会怎样？**
   - **答题抓手**：$B=0$ 保证初始 $\Delta W = BA = 0$，不破坏预训练起点；若都为 0，反向梯度 $\partial L/\partial A = B^T G = 0$、$\partial L/\partial B = G A^T = 0$ 会完全对称死锁学不动；若反过来 $A=0, B\sim\mathcal{N}$，理论上同样满足初始为 0 且可打破对称，但在常规实现中习惯让投影升维矩阵 $B$ 为 0。
2. **`[面经高频]` 为什么很多场景说“SFT 用 LoRA 够用，但 RL（GRPO）或复杂推理往往优先全参”？LoRA 的 `rank` 和 `alpha` 怎么调？**
   - **答题抓手**：LoRA 表达受低秩子空间约束，在分布变化大的长推理/复杂多约束 RL 上容易上限不足或收敛慢（但在算力受限或防灾难性遗忘的垂直 SFT 上很实用）；`alpha/r` 等价于旁路学习率缩放，通常固定 `r=16/32`、`alpha=r` 或 `2r` 即可。
3. **`[面经高频]` MoE 训练和推理最大的工程痛点分别是什么？怎么解决负载不均衡？**
   - **答题抓手**：训练痛点是 **Routing Collapse（热门专家过载、冷门专家饿死）**与 **EP（专家并行）的 All-to-All 通信瓶颈**，靠 Auxiliary Load Balancing Loss 或 DeepSeek-V3 的无辅助损失动态偏置（Auxiliary-Loss-Free Balancing）解决；推理痛点是总参数全驻显存、小 batch 下严重 **Memory-bandwidth-bound**（读一堆权重只算少量 token），且 RL 场景下 MoE 训推路由不一致（Routing Replay / GSPO）易引起训练震荡。
