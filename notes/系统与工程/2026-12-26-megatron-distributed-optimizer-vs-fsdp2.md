---
title: Megatron Distributed Optimizer 与 FSDP2 的并行策略对比
date: 2026-12-26
category: 系统与工程
tags: [Megatron, Distributed Optimizer, FSDP2, DDP, ZeRO, All-Gather, Reduce-Scatter, verl, slime]
---

**判断一种并行策略，先问两个问题：每张卡平时保留哪些状态？计算时缺少的参数，什么时候从其他卡收集？** 这两个问题能解释为什么同样使用 Reduce-Scatter 和 All-Gather，训练速度与显存占用却不同。

### Q1. Megatron 和 FSDP2 是同一个层级吗？在强化学习中分别负责什么？

- **要点**：从强化学习系统的分工看，两者都可以承担训练后端的角色。Megatron 提供包括张量、流水线、专家并行在内的多种能力。FSDP2 是 PyTorch 的分片数据并行机制，通常由上层框架组合其他训练组件。
- **例子**：两次实验都用 Ray 调度，训练算法都是 GRPO。Actor 负责学习，Reference 负责计算参考策略概率，Rollout 引擎生成回复。

| 实验 | 训练后端 | Actor 并行方式 | 推理引擎 |
|---|---|---|---|
| slime Run 2 | Megatron | Megatron DDP + Distributed Optimizer | SGLang |
| verl Run 2 | PyTorch FSDP2 | 四路复制，分片组大小为 1 | vLLM |

slime 的四卡启动脚本设定 TP、PP、CP、EP 均为 1，因此 DP = 4。`slime/backends/megatron_utils/arguments.py` 中的 `_set_default_megatron_args` 默认打开 `use_distributed_optimizer`。这里讨论的是这套配置，Megatron 也有其他分片策略。

### Q2. FSDP_SIZE 为 1、2、4 分别代表什么？Device Mesh 如何划分？

- **要点**：`FSDP_SIZE` 表示多少张卡共同分片保存一份模型。设总卡数为 4，分片大小为 S，复制组维度大小就是 4/S。三种配置都有四个数据并行进程，各自处理不同的样本。
- **例子**：用 A、B、C、D 表示四块等大的参数。下图展示常驻状态，省略计算时临时收集的参数。

```text
S = 1，mesh (4, 1)      S = 2，mesh (2, 2)       S = 4，一维 mesh (4,)
GPU0 [ABCD]             GPU0 [AB]  GPU1 [CD]     GPU0 [A]  GPU1 [B]  GPU2 [C]  GPU3 [D]
GPU1 [ABCD]             GPU2 [AB]  GPU3 [CD]
GPU2 [ABCD]
GPU3 [ABCD]
```

以 S = 2 为例，同一行的 GPU 互补，组成分片组。同一列的 GPU 持有相同分片，组成复制组。这种同时复制和分片的布局称为 HSDP。对应 [verl 的 create_device_mesh](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/workers/engine/fsdp/utils/fsdp_utils.py#L1257-L1276)。

### Q3. FSDP_SIZE=1 和普通 DDP 有什么区别？为什么不直接使用 DDP？

- **要点**：两者都在每卡保存完整模型及优化器状态，聚合梯度后各自更新全部参数。区别在实现。普通 DDP 用 Reducer 管理梯度桶，FSDP2 仍使用 `fully_shard`、Device Mesh、DTensor 和参数组的通信调度。
- **例子**：本次每轮 64 道题，每题 4 条回复，共 256 条。若按条数均分，每卡处理 64 条。四卡各自算梯度，梯度同步后各自执行相同的优化器更新。`FSDP_SIZE=1` 仍然用足四张卡。
- **为什么沿用 FSDP2**：可以复用现成的混合精度、checkpoint 和向 vLLM 同步权重的代码。当前 verl 的 FSDP 引擎不能直接改成 `strategy=ddp`。另一个 [Automodel 后端](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/workers/engine/automodel/utils.py#L80-L115) 提供 DDP 选项。本次没有测普通 DDP，无法判断它和 S = 1 谁更快。

### Q4. FSDP2 底层怎么同步梯度？S = 1 真的调用 All-Reduce 吗？

- **要点**：会。PyTorch 2.14.0 的 [foreach_reduce 源码](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L533-L619) 先处理分片维度，再处理复制维度。这里判断的 `world_size` 是分片组大小。下列伪代码省略缩放、缓冲区和异步调度。

```python
if shard_group_size > 1:
    grad = reduce_scatter(local_grad, shard_group)
else:
    grad = local_grad.clone()  # 仅本地复制

if replicate_group is not None:
    dist.all_reduce(grad, group=replicate_group)
```

- **例子**：假设四卡的样本权重相同，按全局平均梯度更新。下图展示归一化后的最终结果，缩放可以在通信前后完成。

```text
             dA  dB  dC  dD
GPU0          1   2   3   4
GPU1          2   3   4   5
GPU2          3   4   5   6
GPU3          4   5   6   7
全局均值    2.5 3.5 4.5 5.5
```

| S | 跨卡通信 | 同步后每卡负责的梯度 |
|---|---|---|
| 1 | 四卡 All-Reduce | 每卡都有 [2.5, 3.5, 4.5, 5.5] |
| 2 | 行内 Reduce-Scatter，再列内 All-Reduce | GPU0、2 各有 [2.5, 3.5]，GPU1、3 各有 [4.5, 5.5] |
| 4 | 四卡 Reduce-Scatter | GPU0 到 GPU3 依次得到 [2.5]、[3.5]、[4.5]、[5.5] |

本次 Actor 开启 `NO_SYNC=1`。[verl 的梯度累积逻辑](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/workers/engine/fsdp/transformer_impl.py#L653-L681) 在非最后一个 micro-batch 调用 `set_requires_gradient_sync(False)`，到最后一次反向才同步。一次同步阶段可以包含多个 NCCL 调用。

### Q5. Megatron Distributed Optimizer 和 FSDP_SIZE=4 都用 Reduce-Scatter 和 All-Gather，差别在哪？

- **要点**：Megatron 常驻完整 BF16 模型，更新后收集各卡的新参数，供后续多次计算复用。FSDP2 全分片时只常驻本卡参数分片，计算某个模块前才临时收集所需参数。本次设置 `reshard_after_forward=True`，前向后重新分片，反向通常需要再次收集。
- **例子**：两者都可以让 GPU0 只更新 A。Megatron 更新后，GPU0 手里是 [A′ B C D]，还需要收集 B′、C′、D′。全分片 FSDP2 更新后，GPU0 只留下 [A′]，等下次计算需要完整参数再收集。

```text
Megatron Distributed Optimizer
完整模型 → 前向 → 反向 → Reduce-Scatter → 分片更新 → All-Gather → 完整新模型

FSDP2，S = 4（按模块示意）
参数分片 → All-Gather → 前向 → 重新分片
         → All-Gather → 反向 → Reduce-Scatter → 分片更新 → 参数分片
```

**梯度缓冲区的易错点**：[Megatron 官方说明](https://docs.nvidia.com/megatron/dist-optimizer)中，Reduce-Scatter 后只有本卡负责的那段梯度有效，完整梯度缓冲区仍可占用显存。不能只看到 Reduce-Scatter 就判定为 ZeRO-2。

| 常驻状态 | FSDP2，S = 1 | Megatron Distributed Optimizer | FSDP2，S = 4 |
|---|---|---|---|
| 计算用模型参数 | 完整副本 | 完整副本 | 分片 |
| 同步后梯度 | 完整 | 本卡分片有效，通常分配完整缓冲区 | 分片 |
| FP32 主权重与 Adam 状态 | 完整 | 分片 | 分片 |
| 类比 | DDP / ZeRO-0 | 近似 ZeRO-1 | 近似 ZeRO-3 |

**显存估算**：为统一口径，假设每参数有 BF16 权重 2 B、FP32 主梯度 4 B、FP32 主权重 4 B、Adam 两个动量共 8 B。设参数量 P、分片卡数 N。

| 理论模型 | 每卡字节数 | P = 0.8B，N = 4 |
|---|---:|---:|
| 全复制 | 18P | 14.4 GB |
| Megatron 分布式优化器 | (6 + 12/N)P | 7.2 GB |
| 全分片 | 18P/N | 3.6 GB |

这里按十进制 GB 计算。FSDP2 的混合精度副本生命周期会改变实际占用，延迟同步也可能保留完整梯度。表中未算激活、临时通信缓冲、参考模型及推理缓存。

### Q6. 为什么四卡 A100 上训练 0.8B 时 FSDP_SIZE=1 更快？

- **要点**：模型在单卡放得下。这台虚拟机四卡拓扑为 PHB，GPU0 到其余三卡均无法直接 P2P 访问。实测 256 MiB All-Reduce 的总线带宽约 6.6 GB/s。减少参数收集有机会缩短训练时间。
- **例子**：假设一次更新累积 8 个 micro-batch，整套 BF16 参数约 1.6 GB，四卡每轮收齐模型时每卡接收约 1.2 GB。

| 策略 | 每次更新累计收集的完整模型等效次数 | 每卡接收的参数量 |
|---|---:|---:|
| FSDP2，S = 1 | 0 | 0 GB |
| Megatron Distributed Optimizer | 约 1 | 1.2 GB |
| FSDP2，S = 4，前向后重新分片 | 约 2 × 8 = 16 | 19.2 GB |

只估算 Actor 前反向及更新相关的参数收集。`NO_SYNC` 可以推迟梯度通信，无法消除各微批次计算所需的参数收集。表中不含梯度通信、参考模型、旧策略概率计算或训练权重到推理引擎的同步。等效次数也不同于 NCCL 调用次数。

**2026-12-25 智星云四卡 A100 40GB 实测**。两组均启用批次均衡、重计算、延迟梯度同步和参数常驻显存，动态预算同为 8,192 tokens/GPU。

| 指标 | S = 4 | S = 1 |
|---|---:|---:|
| Rollout 生成 | 10.16 s | 10.18 s |
| Old Log Prob | 2.87 s | 1.96 s |
| Reference 前向 | 3.37 s | 3.42 s |
| Actor 更新 | 9.06 s | 6.68 s |
| 训练到推理的权重同步 | 0.94 s | 0.39 s |
| 平均步耗时 | 26.85 s | 23.05 s |
| 每卡吞吐量 | 1,851 tokens/s | 2,099 tokens/s |
| 采样平均 GPU 利用率 | 86.26% | 81.66% |
| 采样显存峰值 | 18.79 GiB | 25.89 GiB |

**如何解读**：S = 1 多用了约 7.10 GiB，步耗时降低约 14.2%，主要节省在 Actor 更新。通信 kernel 也能让 GPU 显示忙碌，因此选配置优先看步耗时和有效吞吐。每组只有 3 个预热后样本，平均回复长度分别为 553 和 534 tokens，未用 profiler 拆解通信耗时。

正式训练将 S = 1 的动态预算提高到 16,384 tokens/GPU，400 步平均 21.08 秒/步（含保存，不含另计的评测）。这是已测配置中的选择，不能据此推断普通 DDP 或 Megatron 在相同硬件下的速度排名。
