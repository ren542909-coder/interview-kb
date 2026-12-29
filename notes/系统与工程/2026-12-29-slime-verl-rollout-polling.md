---
title: 实践中slime和verl是否轮询的对比
date: 2026-12-29
category: 系统与工程
tags: [slime, verl, GRPO, Rollout, 轮询, 事件驱动, TransferQueue, Partial Rollout, 性能优化]
---

**当最后一组回答已经生成并完成评分时，负责收集数据的模块怎样知道可以开始训练了？** 本文对比本次实验的两条路径：slime 的默认 SGLang 同步 Rollout，以及 verl V1 的 `sync` 采样器。两个框架都有其他调度方式，结论要和具体路径一起看。

### Q1. verl 中的 poll_interval 是什么？为什么降低轮询间隔能够提高训练效率？

**要点**

`trainer.v1.sampler.poll_interval` 控制 verl V1 采样器在等待 Rollout 结果时，两次检查 TransferQueue 之间休眠多久。单位为秒，默认值为 `2.0`。

在同步训练中，StreamingDataloader 查询已完成且可用于训练的样本组数量。如果还没凑够一个 Batch，就等待一段时间再查。下方省略了失败补采和动态过滤等分支。

```python
while True:
    sampleable_keys, *_ = self._poll_and_evict(global_steps, partition_id)
    if len(sampleable_keys) >= batch_size:
        break
    await asyncio.sleep(self.poll_interval)
```

源码见 [streaming_dataloader.py 的同步采样循环](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/streaming_dataloader.py#L335-L365) 和 [默认配置](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/config/ppo_trainer.yaml#L359-L361)。

**例子**

假设最后一组在第 8.3 秒完成评分并写入队列。以第 0 秒为首次检查时刻，忽略查询和调度开销。

```text
2.0 秒轮询
0 → 2 → 4 → 6 → 8 秒检查，尚未收齐
                  └─ 8.3 秒数据就绪 ───── 10 秒发现就绪
                                     等了 1.7 秒

0.05 秒轮询
8.25 → 8.30 → 8.35 秒
数据一旦就绪，至多再等一个 50 毫秒的轮询周期
```

在训练和推理共用 GPU 的同步流程中，生成工作可能已经结束，训练端却还没开始下一阶段。这段时间可能造成 GPU 空闲。

假设就绪时刻在一个轮询周期内均匀分布，理论平均等待时间为半个周期。

$$
E[T_{\mathrm{wait}}]=\frac{T_{\mathrm{poll}}}{2}
$$

将轮询间隔从 2 秒降低至 0.05 秒，理论平均每步可以节省

$$
\Delta T=\frac{2-0.05}{2}=0.975\text{ s}
$$

**为什么不一直缩短轮询间隔？**

| 轮询间隔 | 理论每秒检查次数 | 理论平均额外等待 |
|---|---:|---:|
| 2.0 s | 0.5 | 1000 ms |
| 0.5 s | 2 | 250 ms |
| 0.1 s | 10 | 50 ms |
| 0.05 s | 20 | 25 ms |
| 0.01 s | 100 | 5 ms |
| 0.001 s | 1000 | 0.5 ms |

缩短到 0.05 秒后，再降至 0.001 秒，理论平均每步只能多节省 24.5 毫秒，查询频率却会增加到原来的 50 倍。每次查询都要读取和处理元数据，实际间隔还受 CPU、队列负载和调度开销影响。

### Q2. slime 没有固定时间轮询，如何判断 Rollout 已经完成？

**要点**

在本次使用的 slime 同步路径中，采样逻辑直接持有异步任务。某组任务完成时，事件循环会唤醒等待结果的协程。可以从一条回答、一道题、一个 Batch 和训练主循环四个层级理解。

| 层级 | 核心 API | 等待对象 |
|---|---|---|
| 单条回答 | `await post()` | SGLang 返回生成结果 |
| 单道题目 | `asyncio.gather()` | 同一道题的 4 个回答都完成 |
| 整个 Rollout Batch | `asyncio.wait()` | 逐步收集 64 个有效样本组 |
| 训练主循环 | `ray.get()` | RolloutManager 返回训练数据 |

#### ① 单条回答如何判断生成结束？

在 `slime/rollout/sglang_rollout.py` 的 `generate()` 中，slime 向 SGLang 发送异步 HTTP 请求，然后挂起当前协程，其他任务可以继续运行。

```python
output = await post(url, payload, headers=headers)
```

SGLang 判断生成何时停止，并在返回的 `meta_info` 中提供 `finish_reason`。slime 根据原因更新样本状态。

| finish_reason | 含义 |
|---|---|
| `stop` | 正常结束，例如生成 EOS |
| `length` | 达到最大生成长度，发生截断 |
| `abort` | 请求被中止，有可能在后续续写 |

HTTP 响应返回后，协程恢复执行，处理生成结果。本次实验还会调用自定义 Reward 给回答评分。

#### ② 一道题的多个回答如何判断生成结束？

`generate_and_rm_group()` 为每个回答创建任务，在组内用 `asyncio.gather()` 等待全部任务结束。

```python
tasks.append(
    asyncio.create_task(generate_and_rm(args, sample, current_sampling_params))
)
# 为组内所有回答创建任务后
group = await asyncio.gather(*tasks)
```

假设 4 个回答同时开始，各自生成和评分的耗时如下。

```text
回答 1   ████████             4 s
回答 2   ████████████         6 s
回答 3   ██████████████████   9 s
回答 4   ██████████           5 s
```

整组要等到第 9 秒才完成。即使前 3 个回答已经交齐，组内仍有 1 个回答在处理，就还不能按完整的四回答组计算 GRPO 组内相对优势。

#### ③ 整个 Rollout Batch 如何判断生成结束？

`generate_rollout_async()` 在组间使用 `FIRST_COMPLETED`。下面省略了任务提交、过滤和补采逻辑。

```python
while len(data) < target_data_size:
    done, state.pendings = await asyncio.wait(
        state.pendings,
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in done:
        group = task.result()
        if len(data) < target_data_size:
            data.append(group)
```

- `state.pendings` 保存尚未完成的题目组任务。
- `done` 包含协程恢复时已经完成的任务，可能同时有多个。
- `FIRST_COMPLETED` 决定什么时候唤醒收集结果的协程。
- `target_data_size` 决定什么时候收够训练数据，本次实验为 64 组。

```text
第 3 秒    第 17 组完成 → 收集这一组，继续等待
第 4 秒    第 32 组完成 → 收集这一组，继续等待
第 5 秒    第 15 组完成 → 收集这一组，继续等待
  …
第 8.3 秒  第 64 个有效组完成 → 满足训练条件
```

**组内要等齐，组间谁先完成就先收谁，整批凑足后才训练。** 先收集结果不代表立即更新模型。

#### ④ 为什么 asyncio.wait() 不需要定时查询？

Python 的 `asyncio.wait()` 会给等待中的任务注册完成回调。下面是 `FIRST_COMPLETED` 路径的简化示意。

```python
def _on_completion(task):
    if not waiter.done():
        waiter.set_result(None)

for task in tasks:
    task.add_done_callback(_on_completion)

await waiter
```

任务完成触发回调，等待的协程随后获得调度机会。外层虽然有 `while` 循环，但在 `await` 处可以挂起，直到有任务完成。这里省去了固定周期的 Batch 状态查询，仍然有网络传输和事件调度开销。

#### ⑤ 训练主循环如何知道 Rollout 已经结束？

在 `train.py` 中，Driver 等待 RolloutManager 的远程调用返回。

```python
rollout_data_ref = ray.get(
    rollout_manager.generate.remote(rollout_id)
)
```

RolloutManager 收齐有效数据、完成后处理并返回结果后，Driver 才继续执行 Actor 训练。这个例子也说明，局部并发处理生成请求和整体按同步步骤训练可以同时成立。

### Q3. 为什么 verl 采用轮询，而 slime 采用事件驱动？两种机制有什么区别？

**要点**

关键在于谁持有真正代表生成完成的任务句柄。slime 的采样协程可以等待本地的组任务，verl V1 的 StreamingDataloader 看到的是远端 Worker 写入 TransferQueue 的状态。

#### ① slime 如何等待任务？

```text
RolloutManager 的采样逻辑
    ├─ 创建并持有 64 个组任务
    ├─ 每个组任务等待 4 个回答完成
    └─ asyncio.wait(FIRST_COMPLETED)
           ↓ 有组完成就唤醒
       收齐 64 个有效组 → 返回训练数据
```

采样逻辑自己创建了这些 Task，因此知道应该等待哪些对象。真正的模型推理仍然在 SGLang 服务中执行。

#### ② verl V1 如何分发任务和收集结果？

在 [AgentLoopWorkerTQ.generate_sequences()](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/agent_loop_tq.py#L62-L111) 中，Worker 在自己的进程里创建后台任务。

```python
task = asyncio.create_task(
    self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i],
                     trace=trace_this_sample)
)
self.background_tasks.add(task)
task.add_done_callback(self.background_tasks.discard)
```

这里采用 `fire-and-forget` 方式。Worker 创建好后台任务，就可以结束这次分发调用。此处的完成回调用于移除 Worker 本地已经结束的任务。

[AgentLoopManagerTQ 分发任务时的 ray.get()](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/agent_loop_tq.py#L297-L314) 等到的是各个 Worker 的分发方法返回。此时回答可能才刚开始生成。要判断一个组真正完成，还要看 [Worker 写回的组状态](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/agent_loop_tq.py#L185-L204)。

```python
session_errors = await _settle_session_tasks(tasks)
status = tq_schema.PROMPT_FAILURE if session_errors else tq_schema.PROMPT_FINISHED
await tq.async_kv_put(
    key=uid,
    partition_id=partition_id,
    tag=tq_schema.prompt_status_tag(status),
)
```

StreamingDataloader 通过 `tq.kv_list()` 获取元数据，再判断哪些组已经完成且可以用于本轮训练。

```text
StreamingDataloader → AgentLoopManager → 多个 AgentLoopWorker
         │                                    │
         │                           调用 vLLM、评分、写回
         │                                    ↓
         └── 定期查询元数据 ────────────→ TransferQueue
                                      P1  FINISHED
                                      P2  RUNNING
                                      P3  FINISHED
```

**例子**

假设老师给 64 名学生布置作业，每人完成 4 道题。

- **事件驱动**。学生交卷时通知老师，老师收到通知就可以登记。
- **轮询**。学生把试卷放入收纳箱，老师每隔 2 秒去看一次。即使试卷已经交齐，老师也可能还不知道。

如果最后一名学生在第 8.3 秒交卷，收到完成通知的老师可以在约 8.3 秒知道结果。每 2 秒检查一次的老师可能要等到第 10 秒才发现。

| 对比维度 | slime 默认同步路径 | verl V1 Sync |
|---|---|---|
| 完成感知 | 等待任务完成事件 | 定期查询队列状态 |
| 持有组任务的模块 | 采样协程 | 独立的 AgentLoopWorker |
| 收集结果的关键操作 | `asyncio.wait()` | `tq.kv_list()` 和 `asyncio.sleep()` |
| 固定周期等待 | 该收集循环没有 | 默认间隔 2 秒 |
| 是否要凑齐训练 Batch | 是 | 是 |

**使用队列必须轮询吗？**

可以让学生把试卷放进收纳箱后再通知老师。同样，Worker 写入 TransferQueue 后也可以发送跨进程通知，采样器收到通知后检查可用组数，并用超时查询处理遗漏的通知。

目前 StreamingDataloader 没有直接持有远端进程的本地 Task。只把 `asyncio.sleep()` 替换为 `asyncio.wait()`，还缺少可供等待的完成信号。引入独立通知需要处理写入顺序、通知遗漏和失败恢复等问题。这些是设计上的取舍，现有源码不足以确定作者最初选择轮询的全部原因。

verl 的 Worker 内部同样使用异步任务和回调，slime 的 `fully_async_rollout.py` 中也有轮询。判断一个框架是否轮询，要说清楚具体模式、哪一层在等待、它等的是什么。

### Q4. 什么是数据生产与消费解耦？为什么 verl 要引入 TransferQueue？

**要点**

- **生产者（Producer）** 负责生成回答、计算奖励并产生训练样本。
- **消费者（Consumer）** 负责获取可用数据，计算 Log Prob、Advantage 和 Loss，进行反向传播及参数更新。

解耦意味着双方通过约定好的存储和状态交换数据。生产者可以先把结果交给队列，消费者再按照训练条件决定何时取、取哪些。两边仍需约定数据格式、版本、容量与完成条件。

#### ① 同步训练中的数据流

在本次 slime 同步实验中，每轮收齐 64 组、共 256 条回答，再交给训练端。训练后更新推理模型权重，开始下一轮。

```text
第 1 轮生成 → 训练 → 更新推理权重 → 第 2 轮生成 → 训练
```

#### ② 引入 TransferQueue 后谁来决定样本何时可用？

```text
Rollout Worker（生产者）
          ↓ 写入轨迹及完成状态
     TransferQueue
          ↓ 采样器选择可用组
训练端（消费者）
```

以第 17 题为例，Worker 写完这道题的 4 条回答并更新状态后，就完成了这道题的交付。此时即使训练端还缺 20 组，Worker 也无需守着第 17 题，等 Actor 用完它才能返回。

| 功能 | 共享数据和状态带来的便利 |
|---|---|
| 异步训推 | 支持生成端和训练端按各自进度工作 |
| Off-policy 管理 | 按模型版本识别过期样本 |
| DAPO 动态采样 | 过滤无效样本组并补充新的生成任务 |
| 断点恢复 | 异步模式下可保存队列状态并恢复未完成任务 |
| 数据传输 | 不同训练模块可以按需读取对应字段 |

**例子**

假设有 8 张 GPU，4 张专门负责推理，4 张专门负责训练。生成一个 Batch 需要 10 秒，训练一个 Batch 需要 8 秒。忽略权重同步和数据传输开销。

| 调度方式 | 第 1 批生成 | 第 1 批训练 | 第 2 批生成 | 第 2 批训练 |
|---|---|---|---|---|
| 同步 | 0–10 s | 10–18 s | 18–28 s | 28–36 s |
| 允许重叠 | 0–10 s | 10–18 s | 10–20 s | 20–28 s |

同步情况下，每完成一批需要

$$
T_{\mathrm{sync}}=T_{\mathrm{rollout}}+T_{\mathrm{train}}=18\text{ s}
$$

异步流水线启动后，理想稳态下相邻两批训练完成的间隔为

$$
T_{\mathrm{async}}\approx\max(T_{\mathrm{rollout}},T_{\mathrm{train}})=10\text{ s}
$$

第一批训练结束仍要等到第 18 秒。节省的时间来自第二批生成和第一批训练的重叠。代价是第二批开始生成时，第一批的新权重还没出来，数据可能出现策略滞后（Policy Staleness）。

**容易混淆的地方**

| 概念 | 解决的问题 |
|---|---|
| 生产与消费解耦 | 生成端和训练端如何交换数据？ |
| 异步训推 | 生成与训练能否在时间上重叠？ |
| 事件驱动与轮询 | 采样器如何知道数据准备完成？ |
| Partial Rollout | 尚未完成的回答如何保留并续写？ |

本次 verl 四卡实验的 `trainer.v1.trainer_mode=sync`。即使使用 TransferQueue，训练和推理依然共用四张卡，按同步顺序执行。上面的八卡时间线仅用于说明调度原理。

### Q5. slime 没有采用相同的 TransferQueue 架构，为什么也能实现 Partial Rollout？

**要点**

Partial Rollout 需要能够中断请求、保留已经生成的内容，并在之后恢复生成。slime 的默认 SGLang 路径可以通过 `RolloutDataSourceWithBuffer` 回收样本组，无需依赖 verl 的队列实现。

**例子**

假设使用以下配置。

```bash
--rollout-batch-size 64
--over-sampling-batch-size 80
--n-samples-per-prompt 4
--partial-rollout
```

提前提交 80 组生成任务，训练只需要 64 个有效组。假设第 8 秒已经收齐 64 组，另外 16 组仍在生成。

```text
                    80 组生成任务
                  /              \
         64 组有效且已完成       16 组仍在生成
                │                       │
           本轮训练数据           中断剩余请求
                │                       │
           更新模型权重           回收有进度的组
                │                       │
                └──── 下一轮取出进度，继续生成
```

#### ① slime 如何实现 Partial Rollout？

在 `slime/rollout/sglang_rollout.py` 中，收齐目标组数后调用 `abort()`，中止仍在执行的请求并等待它们结束。

```python
aborted_samples = await abort(args, rollout_id)
```

启用 `--partial-rollout` 时，如果组内至少有一条被中断且已生成部分 token 的回答，就回收该组。

```python
if aborted_samples:
    data_source.add_samples(aborted_samples)
```

后续取出这些样本时，已完成的回答可以直接复用，未完成的回答带着已有前缀继续生成。生成预算要扣除之前已经使用的长度。

```python
sampling_params["max_new_tokens"] -= sample.response_length
```

例如一条回答最多生成 2048 个 token，上一轮已生成 800 个 token，下一轮最多还能生成 $2048-800=1248$ 个 token。因达到 2048 上限而被截断的回答已经用完预算，和因调度被中断的回答要区分开。

#### ② verl 如何实现 Partial Rollout？

verl V1 的 `colocate_async` 和 `separate_async` 模式使用 `FullyAsyncLLMServerClient`。请求因模式切换被中止后，客户端保留已生成的 token 和 Log Prob，重新提交未完成的请求，为保留的前缀重建 KV Cache，然后继续生成。续写时可能已经切换到更新的权重。

| 对比维度 | slime 默认 SGLang 路径 | verl V1 异步路径 |
|---|---|---|
| 启用方式 | `--partial-rollout` | 异步客户端内置 |
| 保存进度 | Data Buffer 回收样本组 | 客户端保留 token 和 Log Prob |
| 恢复方式 | 后续 Rollout 取出并重新提交 | 请求中断后重试 |
| 是否可能跨权重版本 | 是 | 是 |
| 是否必须靠固定轮询实现续写 | 否 | 否 |

相关实现见 [slime 快速入门中的动态采样与 Partial Rollout](https://github.com/THUDM/slime/blob/main/docs/zh/get_started/quick_start.md) 和 [verl V1 的 Partial Rollout 与策略滞后说明](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/docs/advance/v1_async_trainer.md#partial-rollout-and-staleness)。

#### ③ Partial Rollout 会带来什么问题？

假设一条回答最终生成 1200 个 token，前 800 个由旧策略 $\pi_{\theta_0}$ 生成，中间发生权重更新，后 400 个由新策略 $\pi_{\theta_1}$ 续写。

```text
前 800 个 token           后 400 个 token
████████████████████████│████████████
       旧策略 θ₀         │  新策略 θ₁
                        ↑ 权重更新
```

这条回答混合了两个行为策略。slime 提供 `--mask-offpolicy-in-partial-rollout`，可以将之前生成的 token 对应的 Loss Mask 置零。

```text
旧策略生成的 800 个 token    新策略生成的 400 个 token
[0, 0, 0, …, 0]            [1, 1, 1, …, 1]
```

旧 token 仍作为上下文影响续写和整条回答的奖励，但不直接贡献对应位置的训练 Loss。屏蔽旧位置并不能消除旧前缀造成的所有分布差异。

还需要考虑重建前缀的 Prefill 成本、优先收集快完成样本引起的长度选择偏差，以及保存和恢复进度的开销。

#### ④ Partial Rollout 与轮询优化有什么区别？

假设 256 个回答中，240 个在 5 秒内完成，15 个在 7 秒内完成，最后 1 个需要 10 秒。即使完成通知没有延迟，只要训练必须使用全部 256 个回答，仍然要等到第 10 秒。这就是长尾等待（Straggler Problem）。

| 性能瓶颈 | 产生原因 | 可尝试的优化 |
|---|---|---|
| 轮询等待 | 数据已经准备完成，训练端还没发现 | 缩短轮询间隔、完成事件通知 |
| 长尾等待 | 少数长回答仍在生成，数据还没收齐 | 超采样配合 Partial Rollout、异步调度 |

只提交 64 组且必须收集全部 64 组时，即使开启 Partial Rollout，也没有其他完成组可替代最慢的一组。超采样提供候选组，Partial Rollout 让被中断的计算可以留到后续使用。

本次 slime 和 verl 的 Run 2 均采用同步训推，没有利用 Partial Rollout 跨轮续写。上面的 80 组示例是机制说明。

### Q6. 在实际 GRPO 训练中，如何通过日志和源码发现并优化轮询等待问题？

#### ① 实验背景

使用官方后训练版 Qwen3.5-0.8B，在 verl 框架上进行单机四卡 GRPO 多约束指令遵循训练。

| 参数 | 配置 |
|---|---|
| GPU | 4 × A100-SXM4-40GB |
| 训练 / 推理后端 | FSDP2 / vLLM |
| 训练模式 | Sync，训练和推理共置 |
| Tensor Parallel Size / FSDP Size | 1 / 1 |
| 每步 Prompt 数 | 64 |
| 每题回答数 | 4 |
| 全局每步回答数 | 256 |
| 每个 vLLM 引擎最大并发 | 64 |
| 最大生成长度 | 2048 tokens |
| 每卡动态 token 预算 | 16384 |
| KL Loss Coefficient | 0.02 |
| Thinking | False |

#### ② 通过阶段耗时定位性能瓶颈

在 400 步正式训练中，排除第 1 步冷启动和第 100、200、300、400 步的模型保存步骤，共统计 395 步。阶段评测另行计时。

| 阶段 | 平均耗时 | 占比 |
|---|---:|---:|
| Rollout 生成及等待 | 9.728 s | 47.1% |
| Actor Update | 6.121 s | 29.6% |
| Reference Forward | 2.319 s | 11.2% |
| Old Log Prob | 1.715 s | 8.3% |
| 权重同步 | 0.408 s | 2.0% |
| Advantage | 0.168 s | 0.8% |
| 样本落盘 | 0.142 s | 0.7% |
| **单步总耗时** | **20.674 s** | **100%** |

Rollout 生成及等待占单步时间的近一半，因此优先分析 `timing_s/gen`。这项计时包含任务提交、等待样本就绪和相关数据处理，不能直接等同于 GPU 的纯推理计算时间。

#### ③ 从实际训练日志发现异常

从正式训练的 `production.log` 中抽取以下记录。

| Step | Rollout 生成及等待耗时 |
|---|---:|
| 2 | 10.195 s |
| 3 | 10.169 s |
| 4 | 10.193 s |
| 5 | 10.170 s |
| 6 | 10.175 s |
| 50 | 10.185 s |
| 51 | 8.156 s |
| 52 | 10.170 s |

第 50 步到第 51 步突然快了约 2 秒，第 52 步又慢了约 2 秒。只看这 3 步，有可能碰巧是第 51 步回答较短。继续把 395 步的 `timing_s/gen` 四舍五入到 0.1 秒，统计所有出现过的值。

| 生成及等待耗时 | 出现次数 | 占比 |
|---|---:|---:|
| 8.1 s | 2 | 0.51% |
| **8.2 s** | **85** | **21.52%** |
| 8.5 s | 1 | 0.25% |
| 8.6 s | 1 | 0.25% |
| **10.2 s** | **296** | **74.94%** |
| 10.3 s | 3 | 0.76% |
| 10.4 s | 2 | 0.51% |
| 10.5 s | 2 | 0.51% |
| 10.6 s | 3 | 0.76% |

下面按 0.2 秒间隔展示部分刻度，完整计数见上表。

```text
耗时         步数分布
 8.2 s       █████████                       85
 8.4 s                                        0
 8.6 s       ▏                                1
 8.8 s                                        0
 9.0 s                                        0
 9.2 s                                        0
 9.4 s                                        0
 9.6 s                                        0
 9.8 s                                        0
10.0 s                                        0
10.2 s       ██████████████████████████████  296
```

$$
\frac{296+85}{395}\times100\%=96.46\%
$$

**395 步中有 381 步集中在 8.2 秒和 10.2 秒，两个峰恰好相差 2 秒。** 如果每一步生成的回答长短不同，为什么几乎看不到 9 秒附近的记录？这提示我们检查采样器是否按固定间隔感知完成状态。

#### ④ 为什么固定时间轮询会导致阶梯状分布？

假设采样器只在第 0、2、4、6、8、10、12 秒检查数据是否收齐。下表是解释原理的假设数据，实际日志没有单独记录每一步最后一组写入队列的时刻。

| 示例步骤 | 数据实际就绪时间 | 训练端发现时间 | 额外等待 |
|---|---:|---:|---:|
| 1 | 7.1 s | 8 s | 0.9 s |
| 2 | 7.6 s | 8 s | 0.4 s |
| 3 | 7.9 s | 8 s | 0.1 s |
| 4 | 8.1 s | 10 s | 1.9 s |
| 5 | 8.5 s | 10 s | 1.5 s |
| 6 | 9.2 s | 10 s | 0.8 s |
| 7 | 9.8 s | 10 s | 0.2 s |

**对比 7.9 秒和 8.1 秒最容易看出问题。** 前者赶上第 8 秒的检查，后者刚好错过，必须等到第 10 秒。数据只晚了 0.2 秒准备好，日志里的耗时却跳了 2 秒。

设 $T_{\mathrm{ready}}$ 为数据实际准备完成的时间，$T_{\mathrm{poll}}$ 为固定轮询周期，$T_{\mathrm{detect}}$ 为采样器发现数据已经就绪的时间。理想情况下，从首次检查开始计时，有

$$
T_{\mathrm{detect}}=
\left\lceil\frac{T_{\mathrm{ready}}}{T_{\mathrm{poll}}}\right\rceil
\times T_{\mathrm{poll}}
$$

其中 $\lceil x\rceil$ 表示向上取整。代入上面的例子：

$$
\left\lceil\frac{7.9}{2}\right\rceil\times 2=8\text{ s},
\qquad
\left\lceil\frac{8.1}{2}\right\rceil\times 2=10\text{ s}
$$

```text
训练端发现时间
12 s │                         ○────────●
10 s │             ○───────────●
 8 s │ ○───────────●
     └─┬───────────┬───────────┬────────┬─→ 数据实际就绪时间
       6 s         8 s        10 s     12 s
       ○ 左端不包含，● 右端包含
```

横轴上的就绪时刻可以连续变化，纵轴上的发现时刻却只能一阶一阶地跳。**时间映射呈阶梯状，统计出来的直方图就可能出现相隔固定周期的多个峰。**

真实代码在查询和处理之后才开始休眠。任务分发、队列读写、进程调度等也会占用时间，所以 8 秒和 10 秒附近可能出现 8.2 秒和 10.2 秒的峰。仅凭直方图不能确定每一步真实等待了多久，也不能把多出的 0.2 秒归给某一个具体操作。

#### ⑤ 通过阅读源码验证假设

先看 [trainer_base.py 的生成阶段计时](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_base.py#L713-L722)。省略指标合并等无关代码后，调用关系如下。

```python
with marked_timer("gen", timing_raw, color="red"):
    self.on_sample_begin()
    batch, off_policy_metrics, _ = self._sample_replay(
        global_steps=self.global_steps,
        partition_id="train",
        batch_size=sample_batch_size,
    )
    self.on_sample_end()
```

`_sample_replay()` 在 `gen` 计时范围内，因此等待结果的时间也会进入日志。再沿采样调用追踪到 Q1 的同步循环，发现未收齐时会执行

```python
await asyncio.sleep(self.poll_interval)
```

最后核对本次实际运行的配置以及 `ppo_trainer.yaml` 中的默认值。

```yaml
trainer:
  v1:
    trainer_mode: sync
    sampler:
      poll_interval: 2.0
```

轮询间隔与两个峰值的距离一致。[verl PR #8596](https://github.com/verl-project/verl/pull/8596) 也曾针对 Qwen3.5-0.8B 的短步骤训练讨论这类等待，并将轮询间隔开放为可配置参数。具体到本机四卡，仍要做控制变量实验。

#### ⑥ 设计控制变量实验

固定同一台四卡 A100、相同模型、输入题目和评分规则。每步 64 题，每题 4 个回答，每个 vLLM 引擎最大并发 64，最大生成长度 2048，每卡动态 token 预算 16384。除独立输出路径和实验名外，两组只有轮询间隔不同。

```bash
# A 组
trainer.v1.sampler.poll_interval=2.0

# B 组
trainer.v1.sampler.poll_interval=0.05
```

两组各运行 11 步，都使用 verl 原生 Console、TensorBoard、File Logger 和 Torch Profiler。第 1 步包含冷启动，第 4 步在 rank 0 采集训练和推理追踪，比较时排除这两步。每组保留第 2、3、5–11 步，共 9 步。

#### ⑦ 实际实验结果

先比较每一步的 `timing_s/gen`。逐步数值保留两位小数，均值和平均差用原始精度分别计算。

| Step | A 组 2.0 s | B 组 0.05 s | 节省时间 |
|---|---:|---:|---:|
| 2 | 10.19 s | 9.16 s | 1.03 s |
| 3 | 10.19 s | 8.97 s | 1.22 s |
| 5 | 10.23 s | 9.80 s | 0.43 s |
| 6 | 10.26 s | 9.31 s | 0.95 s |
| 7 | 10.54 s | 9.11 s | 1.43 s |
| 8 | 10.22 s | 9.91 s | 0.31 s |
| 9 | 10.22 s | 9.63 s | 0.59 s |
| 10 | 12.23 s | 10.79 s | 1.44 s |
| 11 | 12.26 s | 10.21 s | 2.05 s |
| **平均** | **10.706 s** | **9.655 s** | **1.050 s** |

B 组的 9 个步骤都更快，耗时也不再明显集中在原来的 2 秒间隔上。接着检查整步时间、吞吐和生成工作量。

| 性能指标 | A 组 2.0 s | B 组 0.05 s | 变化 |
|---|---:|---:|---:|
| Rollout 生成及等待 | 10.706 s | 9.655 s | **↓9.81%** |
| Old Log Prob | 2.140 s | 2.005 s | ↓6.3% |
| Reference Forward | 2.907 s | 2.976 s | ↑2.4% |
| Actor Update | 7.235 s | 7.337 s | ↑1.4% |
| 权重同步 | 0.507 s | 0.504 s | ↓0.7% |
| **单步总耗时** | **23.947 s** | **22.863 s** | **↓4.52%** |
| **每卡吞吐量（tokens/s）** | **2327** | **2437** | **↑4.72%** |
| 平均回复长度（tokens） | 661.94 | 661.81 | 基本一致 |
| Actor 峰值预留显存 | 20.10 GiB | 20.02 GiB | 基本一致 |

两组实际输入和 Ground Truth 的校验值一致，平均回答长度相差约 0.13 个 token。吞吐按这 9 步的 Prompt 与回答 token 总数，除以整步累计耗时和 4 张 GPU 计算。它衡量整步处理量，包含训练阶段的时间。

#### ⑧ 理论分析与实际结果是否一致？

| 指标 | 平均每步节省时间 |
|---|---:|
| 理想模型下的轮询等待 | $(2-0.05)/2=0.975$ s |
| 生成及等待实测 | $10.7057-9.6553=1.0504$ s |
| 整个训练步骤实测 | $23.9467-22.8632=1.0835$ s |

三者量级接近。其他阶段耗时有小幅波动，生成及等待的下降解释了绝大部分整步收益。这个改动缩短了发现数据已就绪的延迟，无需改变 vLLM 解码算子或 Actor 的计算方式。

如果每步收益能保持到 400 步，仅训练步骤预计可节省

$$
400\times1.0835=433.4\text{ s}\approx7.22\text{ min}
$$

**结论的边界**

- 正式训练的 395 步用于发现异常。只有独立 A/B 短测的相同步骤用于估算本次改动的收益。不能拿正式训练的 20.674 秒和 B 组的 22.863 秒直接比较。
- 两组平均回复长度接近，单步生成仍有随机性。第 11 步相差 2.05 秒，超过理想模型的一个轮询周期，不能把全部差异都算作轮询等待。
- 这次每个配置只跑了一轮。结果支持在当前负载下缩短轮询间隔，但还没有证明 0.05 秒最优。7.22 分钟是外推值，尚未通过完整 400 步训练验证。

### 面试追问与答题要点

#### 公开面经与题库改编

以下问题按公开面经和题库的考点改写，回答结合本次四卡实验。来源为个人面经或整理文章，不代表公司官方题库。

1. **从一道 Prompt 开始，讲清 GRPO 一轮训练的数据流。为什么同一道题要生成多个回答？** [牛客 · 后训练实习生二面回忆，第 2 题](https://www.nowcoder.com/discuss/864605093486682112)

   **答题要点**　每道题采样 4 条回答并逐条打分，用同题的组内相对奖励构造优势。本次共 64 组、256 条回答。训练端计算旧策略和参考策略的 Log Prob、优势与策略损失，更新 Actor 后把权重同步给推理引擎。若只收到 3 条就提前用它们做标准化，组均值和方差可能改变。

2. **GRPO 中哪些情况会让数据变旧？扩大 Batch 一定会造成 Off-policy 吗？** [牛客 · 后训练实习生二面回忆，第 6 题](https://www.nowcoder.com/discuss/864605093486682112)

   **答题要点**　先看采样用的行为策略和更新时的策略是否一致。同一份权重收集更大的 Batch，本身不会产生新的权重版本。对一批数据连续更新多次，或在异步流程中使用旧权重产生的轨迹，都会拉大策略差异。可以限制版本滞后、减少旧数据复用，并记录采样时的 Log Prob 和权重版本。

3. **少数长回答拖慢整批 GRPO，怎么提高 GPU 利用率？** [slime 面试题整理，Q1](https://keepkeen.github.io/blog/slime-company-interview-questions/)

   **答题要点**　先对齐最后一组完成、采样器发现就绪和训练开始三个时刻。最后一组仍在生成，考虑超采样和断点续写。数据早已就绪，优先排查轮询和交接。比较相同有效工作量下的整步耗时，同时检查截断率、回收比例和长回答是否被系统性推迟。

4. **训推共置和训推分离怎么选？异步训练还要额外关注什么？** [slime 面试题整理，Q19–Q20](https://keepkeen.github.io/blog/slime-company-interview-questions/)

   **答题要点**　先区分 GPU 如何分配和训练、生成能否重叠。四卡共置要看显存容量、引擎切换和权重同步耗时。分离后要平衡生产速度与消费速度，避免训练卡等数据或队列积压。用队列长度、版本差、有效吞吐和验证集质量判断异步换来的收益。

#### 本次实验的延伸追问

5. **两个框架都用 asyncio 和 Ray，为什么一个能等事件，另一个还要轮询？**

   **答题要点**　看等待对象代表什么。slime 采样协程的 Task 完成意味着这一组已经处理完。verl V1 的远程分发方法返回时，Worker 可能刚创建后台任务。最终完成状态由 Worker 写入队列，采样器需要另一个跨进程信号才能直接等待这一事件。

6. **日志里 8.2 秒和 10.2 秒两个峰能证明有 2 秒轮询吗？你如何验证？**

   **答题要点**　两个峰只能提示假设。用 7.9 秒和 8.1 秒的例子解释阶梯现象，再核对计时边界、源码与生效配置。固定题目和并发，只改 2.0 秒到 0.05 秒。短测生成及等待下降 9.81%，整步下降 4.52%，每卡吞吐提高 4.72%。要进一步归因，应直接量出队列就绪到采样器发现的时间。

7. **既然 B 组每一步都更快，能否断言 vLLM 解码提速了 9.81%？为什么不把间隔设为 1 毫秒？**

   **答题要点**　`timing_s/gen` 包含等待。要判断解码速度，需要看引擎侧生成 token 数和实际解码时间。50 毫秒再降到 1 毫秒，理论平均只省 24.5 毫秒，却把查询频率放大 50 倍。应同时测队列查询耗时、CPU 开销和整步吞吐。

8. **只给 slime 增加 `--partial-rollout`，能否让这次 64 组训练提前开始？**

   **答题要点**　提交 64 组且必须收齐 64 组，仍然要等最慢的一组。提交 80 组并允许选取先完成的 64 个有效组，才有机会提前切换训练。Partial Rollout 负责保留剩余请求的进度，续写时还要关注旧策略 token、重建前缀的开销和样本选择偏差。
