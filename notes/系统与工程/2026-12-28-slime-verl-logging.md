---
title: slime和verl框架的日志对比
date: 2026-12-28
category: 系统与工程
tags: [slime, verl, TensorBoard, RL-Insight, GRPO, Megatron, SGLang, PyTorch Profiler]
---

**看日志配置时，先区分三个问题。框架采集了什么？指标写到哪里？如果某个阶段很慢，能否从记录中找到原因？** 以下按本次单机四卡 GRPO 实验使用的 slime（Megatron + SGLang）和 verl（FSDP2 + vLLM）对比。不同版本和后端的指标可能有差异。

### Q1. slime 和 verl 分别如何配置日志？有哪些区别？

slime 用独立命令行开关选择日志后端，verl 用 Hydra 的 `trainer.logger` 列表统一管理。

| 配置项 | slime | verl |
|---|---|---|
| 控制台 | 默认 INFO | `console` |
| TensorBoard | `--use-tensorboard`，默认关闭 | `tensorboard` |
| WandB | `--use-wandb`，默认关闭 | `wandb` |
| 结构化 JSONL 指标 | 可自行扩展 | `file` |
| RL-Insight | 当前版本未发现原生集成 | `rl_insight` |
| 训练样本 | `--save-debug-rollout-data` | `trainer.rollout_data_dir` |
| 评测样本 | 同一开关，按文件名区分 | `trainer.validation_data_dir` |

verl 在 `verl/trainer/config/ppo_trainer.yaml` 中的默认配置如下。启动脚本传入的同名 Hydra 参数可以覆盖默认值。

```yaml
trainer:
  logger: ["console", "wandb"]
```

三类日志可以独立配置。

- **指标日志**保存每步的 Reward、Loss、KL 和吞吐量等标量。
- **样本日志**保存每条 Prompt、Response、Reward，便于逐题复核。
- **运行日志**记录进程启动、警告和异常，可用 `tee` 保存终端输出。

### Q2. 训练和推理效率指标默认就会采集吗？

两个框架在关键路径中内置了计时器。正常执行到相应阶段时会自动计时，日志后端决定如何展示和保存。请求排队等指标还依赖推理引擎返回相应字段。

**slime 的计时路径**

在 `slime/backends/megatron_utils/actor.py` 中，函数装饰器记录整个权重同步过程，上下文管理器记录指定代码块。

```python
@timer
def update_weights(self):
    ...
    self.weight_updater.update_weights()

with timer("actor_train"):
    ...
```

`slime/observability/train_metric_utils.py` 汇总计时结果，并为指标加上统一前缀和后缀。

```python
log_dict = {
    f"perf/{key}_time": val
    for key, val in log_dict_raw.items()
}
```

随后 `logger.info()` 打印到控制台，`logging_utils.log()` 根据 `args.use_tensorboard` 和 `args.use_wandb` 分发指标。

**verl 的计时路径**

`verl/trainer/ppo/v1/trainer_base.py` 通过 `marked_timer` 记录各阶段的耗时。下面省略了阶段内部逻辑。

```python
with marked_timer("gen", timing_raw):
    ...
with marked_timer("old_log_prob", timing_raw):
    ...
with marked_timer("ref", timing_raw):
    ...
with marked_timer("update_actor", timing_raw):
    ...
```

Trainer 汇总指标后调用 `self.logger.log(data=metrics, step=self.global_steps)`，由 `Tracking` 分发给配置的后端。

```text
slime                              verl
@timer / timer()                   marked_timer()
       ↓                                 ↓
    Timer()                          timing_raw
       ↓                                 ↓
 log_perf_data()                   _compute_metrics()
       ↓                                 ↓
 logging_utils.log()                Tracking.log()
```

**容易混淆的例子**　之前的 slime GSM8K 实验中，`log_timers_to_tensorboard=False`，同时 `use_tensorboard=True`。TensorBoard 仍然记录了 `perf/actor_train_time` 等指标，因为前者控制 Megatron 自身的 Timer，slime 还有独立的计时和写入路径。

### Q3. 两个框架分别提供哪些 RL 指标和性能指标？

下表按诊断用途对应。具体指标是否出现取决于算法、实际执行分支以及后端，名称相近也需要核对统计口径。

| RL 指标 | slime | verl |
|---|---|---|
| 训练奖励 | `rollout/rewards` | `critic/rewards/mean` |
| 策略梯度损失 | `train/pg_loss` | `actor/pg_loss` |
| 梯度范数 | `train/grad_norm` | `actor/grad_norm` |
| KL Loss | `train/kl_loss` | `actor/kl_loss` |
| PPO KL | `train/ppo_kl` | `actor/ppo_kl` |
| 裁剪比例 | `train/pg_clipfrac` | `actor/pg_clipfrac` |
| 回复长度 | `rollout/response_len/mean` | `response_length/mean` |
| 截断或触及长度上限 | `rollout/truncated_ratio` | `response_length/clip_ratio` |
| 训推对数概率差异 | `train/train_rollout_logprob_abs_diff` | `training/rollout_logprobs_diff_mean` |
| 组内奖励零方差 | `rollout/zero_std/count_*` | 本次实验未见直接对应指标 |

| 性能指标 | slime | verl |
|---|---|---|
| 单步耗时 | `perf/step_time` | `timing_s/step` |
| Rollout 阶段 | `perf/rollout_time` | `timing_s/gen` |
| Actor 更新 | `perf/actor_train_time` | `timing_s/update_actor` |
| 旧策略概率计算 | `perf/log_probs_time` | `timing_s/old_log_prob` |
| 参考模型前向 | `perf/ref_log_probs_time` | `timing_s/ref` |
| 权重同步 | `perf/update_weights_time` | `timing_s/update_weights` |
| 模型保存 | `perf/save_model_time` | `timing_s/save_checkpoint` |
| 计算效率 | `perf/actor_train_tflops` | `perf/mfu/actor` |
| 吞吐量 | `perf/tokens_per_gpu_per_sec` | `perf/throughput` |

**为什么两个吞吐量不能直接比较？**

- slime 的 Rollout 吞吐量 = 生成 token 总数 ÷ Rollout 秒数 ÷ 推理 GPU 数量。
- verl 的整体吞吐量 = Batch 总 token 数 ÷ Step 秒数 ÷ GPU 数量。

例如，假设四卡在 10 秒内生成 12 万个 token，加上输入共 16 万个 token，完整 Step 耗时 20 秒。同一次运行按第一种口径为 3,000 tokens/s/GPU，按第二种口径为 2,000 tokens/s/GPU。比较框架性能时，要统一工作负载、token 范围和计时起止点。

### Q4. RL-Insight 和 TensorBoard 有什么区别？

在当前 verl 集成中，TensorBoard 主要展示 Trainer 汇总的标量曲线。RL-Insight 还能汇集各个 Worker 的运行状态、推理服务指标和数据队列指标。

| 功能 | TensorBoard | RL-Insight |
|---|---|---|
| Reward、Loss、KL、梯度范数和阶段耗时 | 支持 | 支持 |
| Worker 状态时间线 | 当前默认未采集 | 支持 |
| vLLM、SGLang 引擎指标 | 当前默认未采集 | 需开启引擎统计 |
| TransferQueue 指标 | 当前默认未采集 | 需开启指标端点 |
| 请求级追踪 | 当前默认未采集 | 需额外配置 |
| 可视化界面 | TensorBoard | Grafana |

**例子**　假设 `timing_s/gen=10`，四个推理 Worker 的执行时间却分别为 10、6、8、5 秒。

```text
时间       0s        5s        10s
Worker 0   ████████████████████
Worker 1   ████████████........
Worker 2   ████████████████....
Worker 3   ██████████..........
           █ 执行    . 等待
```

从汇总耗时可以发现生成阶段慢。再看 Worker 时间线，才能判断有没有少数长请求拖慢整个批次。Worker 等待也不一定代表物理 GPU 空闲。

部署好 RL-Insight 服务及采集组件后，verl 可以同时启用多个后端。

```bash
'trainer.logger=[console,tensorboard,file,rl_insight]'
actor_rollout_ref.rollout.disable_log_stats=False
```

### Q5. 如何对 Rollout、训练和通信进行精细化分析？

| 分析层次 | slime | verl |
|---|---|---|
| 阶段计时 | Timer | marked_timer |
| 单条样本追踪 | Trace Timeline Viewer | Agent Loop 等追踪机制 |
| 推理端分析 | SGLang Profiler | Rollout Profiler |
| 训练端分析 | TrainProfiler | Global Profiler 与角色配置 |
| 分布式在线监控 | Prometheus 等 | RL-Insight |
| GPU Kernel 与通信时间线 | PyTorch Profiler、Nsight Systems | PyTorch Profiler、Nsight Systems |

**slime 样本时间线**　用 `--save-debug-rollout-data` 保存样本。若已有的 dump 包含 trace，可以直接离线查看生成、奖励模型调用、排队耗时及长尾请求。

```bash
python tools/trace_timeline_viewer.py "$RUN_DIR/rollout_data/0.pt" --no-serve
```

**slime 推理端**　以下示例从 Router 获取推理引擎列表，采集 CPU 和 GPU 活动，按 Prefill、Decode 分析。Router 地址以实际日志为准。这里的 3 步指推理引擎执行步，和 GRPO 更新步数含义不同。

```bash
python tools/profile_rollout.py \
    --router-url http://127.0.0.1:3000 \
    --action start --num-steps 3 \
    --activities CPU GPU --profile-by-stage \
    --output-dir "$RUN_DIR/profiler/rollout"

python tools/analyze_profile.py \
    --profile-dir "$RUN_DIR/profiler/rollout" \
    --all-ranks --top-n 20
```

**slime 的 Megatron 训练端**　将以下参数加入短测启动命令。Profiler 使用 `--tensorboard-dir` 作为 Trace 路径，需与常规标量日志目录区分。

```bash
--use-pytorch-profiler
--profile-step-start 10
--profile-step-end 12
--tensorboard-dir "$RUN_DIR/profiler/train"
```

**verl 的训练端和推理端**　两端运行在不同进程，需要分别打开采集开关。以下为 Hydra 参数片段。

```bash
global_profiler.tool=torch
'global_profiler.steps=[10,11]'
global_profiler.save_path="$out/profiler"

actor_rollout_ref.actor.profiler.enable=True
actor_rollout_ref.actor.profiler.all_ranks=True
actor_rollout_ref.actor.profiler.tool_config.torch.discrete=False

actor_rollout_ref.rollout.profiler.enable=True
actor_rollout_ref.rollout.profiler.all_ranks=True
actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=True
```

以上 Profiler 配置来自源码和示例，未在原实验服务器上运行验证。短测时先看请求排队、Prefill、Decode、KV Cache 和 Reward，再看训练前向、反向、梯度重计算、优化器更新。通信侧重点看 AllReduce、AllGather、ReduceScatter 及训练端向推理端同步权重的时间。

**为什么不能把所有 NCCL Kernel 耗时直接相加来估计优化空间？**

假设计算和通信分别耗时 5 秒和 3 秒，且没有其他开销。

| 配置 | 计算 | 通信 | 重叠 | 总耗时 |
|---|---:|---:|---:|---:|
| A | 5 s | 3 s | 0 s | 8 s |
| B | 5 s | 3 s | 2.5 s | 5.5 s |

B 中只有 0.5 秒通信没有被计算覆盖。判断通信瓶颈时应检查关键路径上的暴露通信时间（Exposed Communication Time）。

### Q6. 如何根据实际日志判断强化学习训练的效率瓶颈？

**实际案例**　Qwen3.5-0.8B 在四卡 A100 上运行 verl GRPO。400 步中剔除首步与 4 个保存步骤，剩余 395 步。阶段评测另行计时。

| 阶段 | 平均耗时 | 占比 |
|---|---:|---:|
| Rollout 生成及等待 | 9.728 s | 47.1% |
| Actor Update | 6.121 s | 29.6% |
| Reference Forward | 2.319 s | 11.2% |
| Old Log Prob | 1.715 s | 8.3% |
| 权重同步 | 0.408 s | 2.0% |
| Advantage | 0.168 s | 0.8% |
| 样本落盘 | 0.142 s | 0.7% |
| **总耗时** | **20.674 s** | **100%** |

**从耗时分布发现问题**　将 `timing_s/gen` 四舍五入到 0.1 秒后，296 步落在 10.2 秒，85 步落在 8.2 秒，其余 14 步分布在其他值。为什么两个峰恰好相差 2 秒？

verl V1 的 `trainer_base.py` 把 `_sample_replay()` 包含在 `gen` 计时范围内。该实验的同步采样配置为 `trainer.v1.sampler.poll_interval=2.0`。`streaming_dataloader.py` 在样本尚未收齐时会等待后再检查。

```python
while True:
    # 检查可用样本数量，省略过滤和补采样逻辑
    if has_enough:
        break
    await asyncio.sleep(self.poll_interval)
```

假设第 8 秒检查时样本还没收齐，第 8.3 秒最后一条生成完成，第 10 秒才再次检查，那么这一步可能多等 1.7 秒。

slime 的 `sglang_rollout.py` 在对应主循环中使用异步任务通知。

```python
done, state.pendings = await asyncio.wait(
    state.pendings, return_when=asyncio.FIRST_COMPLETED
)
```

任一任务完成即可唤醒等待协程。这里没有相同的固定两秒轮询。现有时间分布与轮询机制吻合，但还不能确定实际损失。下一轮可以固定其他条件，单独对比 2.0、0.5 和 0.1 秒，记录样本就绪到 Trainer 收到数据的延迟以及 CPU 开销。

**判断效率边界的步骤**

1. 用阶段耗时和吞吐定位耗时最大的部分，统一输入、输出长度和计时口径。
2. 对齐各 Worker 的时间线，区分执行、等待和长尾请求。
3. 用 Profiler 查看热点算子、显存、通信及计算重叠。
4. 固定工作负载，每次只改一项配置。充分预热后重复测量，比较均值、中位数和 P90。
5. 关闭重型 Profiler，验证相同训练与评测任务的总耗时，并检查训练效果是否保持。

GPU 利用率达到 100% 也可能有大量时间花在低效访存或通信上。最终应以完成相同有效工作量的端到端时间和模型质量判断优化是否有效。
