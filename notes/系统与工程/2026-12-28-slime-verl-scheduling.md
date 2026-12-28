---
title: slime和verl调度方式对比
date: 2026-12-28
category: 系统与工程
tags: [slime, verl, Trainer, Partial Rollout, GRPO, 异步强化学习]
---

### Q1. verl 有哪些 Trainer？它们分别负责什么？

**要点**

看调度方式，先问两个问题。训练和推理是否共用 GPU？凑齐一个训练批次时，尚未生成完的请求怎么办？

当前 verl V1 PPO 入口内置 3 个 Trainer，均继承自 `PPOTrainer`。

| trainer.v1.trainer_mode | 对应类 | GPU 分配 | 未完成的生成请求 |
|---|---|---|---|
| `sync` | `PPOTrainerSync` | 训推共用，交替执行 | 按需派发，收齐本批再训练，不跨步续写 |
| `colocate_async` | `PPOTrainerColocateAsync` | 训推共用，交替执行 | 允许中断，权重更新后继续生成 |
| `separate_async` | `PPOTrainerSeparateAsync` | 默认使用独立资源池，可并行计算 | 推理端可在训练期间持续生成，支持跨步续写 |

**例子**

四卡实验同时使用了 `PPOTrainerSync`、GRPO 和 FSDP2。三者分别决定**何时采样和训练、如何估计优势、怎样在多卡上执行训练**。类名中的 PPO 不限制优势估计器只能用 GAE。

### Q2. get_trainer_cls() 如何根据配置选择 Trainer？

**要点**

导入 `verl.trainer.ppo.v1` 时，包的 `__init__.py` 会导入三个子类。Python 执行类定义上的装饰器，把配置名和类的对应关系写入 `TRAINER_REGISTRY`。

```python
@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    ...
```

注册完成后的字典可理解为

```python
TRAINER_REGISTRY = {
    "sync": PPOTrainerSync,
    "colocate_async": PPOTrainerColocateAsync,
    "separate_async": PPOTrainerSeparateAsync,
}
```

**例子**

假设 `config.trainer.v1.trainer_mode == "sync"`，在 `TaskRunnerV1.run()` 中，代码可简化为

```python
trainer_cls = get_trainer_cls(config.trainer.v1.trainer_mode)
# 等价于 trainer_cls = PPOTrainerSync，拿到类

self.trainer = trainer_cls(config=config)
# 等价于 self.trainer = PPOTrainerSync(config=config)，此时才创建对象

self.trainer.init_tokenizer()
self.init_streaming_dataloader()
self.trainer.init(streaming_dataloader=self.streaming_dataloader)
self.trainer.fit(streaming_dataloader=self.streaming_dataloader)
```

名称拼错时，`get_trainer_cls()` 会抛出 `ValueError` 并列出可用名称。

相关源码见 [main_ppo.py](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/main_ppo.py#L171-L202) · [模块导入](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/__init__.py#L15-L20) · [注册与查找](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_base.py#L2250-L2277)

### Q3. 为什么 PPOTrainerSync 只有几十行，却能完成整个训练？

**要点**

父类负责公共训练流程，子类重写生命周期钩子（Hooks）。父类调用 `self.on_step_end()` 时，Python 根据 `self` 的实际类型选择实现。这体现了继承、多态和模板方法模式（Template Method Pattern）。

**例子**

沿着同步模式的一步训练往下读，缩进表示调用层级，省略部分计算和日志。

```text
PPOTrainer.fit()
├── step()
│   └── _step_once()
│       ├── _sample_replay()             取一批样本
│       ├── self.on_sample_end()         调用同步子类，让推理副本休眠
│       └── 计算概率、优势，更新 Actor
├── 按间隔保存 checkpoint
├── self.on_step_end()                   调用同步子类，把权重同步到推理端
└── 按间隔执行 _validate()
```

`on_init_end()` 还会在初始化加载权重后做一次同步。需要分清两个动作：优化器更新 Actor 参数，`checkpoint_manager.update_weights()` 再将参数传给推理端。

相关源码见 [父类 fit、step 和 _step_once](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_base.py#L500-L735) · [同步子类](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_sync.py#L24-L44)

### Q4. 三种模式的执行顺序如何？Partial Rollout 为什么能减少等待？

**要点**

只有 `separate_async` 在训练计算期间仍可使用独立 GPU 生成下一批数据。`colocate_async` 的主要收益来自提前派发请求、减少等待长回复的时间。

**例子**

以下时间仅用于说明机制。设每步需要 4 个完整的 Prompt 组，A、B、C、D 分别需要 2、3、4、15 秒完成。每组可以包含同一题目的多条回答。

- **sync** 只派发 A 到 D，必须等到第 15 秒。四张卡先做 Rollout，再做 Training，最后同步权重。
- **colocate_async** 额外派发 E、F，假设分别需要 5、11 秒。第 5 秒已有 A、B、C、E 四组可用。推理端中断 D、F 并休眠，训练完成后同步权重，再恢复生成。当前训练使用的是已完成的组。
- **separate_async** 假设 GPU 0、1 训练，GPU 2、3 推理。训练端从 TransferQueue 取出一批数据更新模型时，推理端仍可继续生成其他样本。启用可选的 `hybrid_rollout.enable_switch` 后，空闲训练卡也能临时参与生成。

```text
sync            四卡  [收齐本批] [训练] [同步] [下一批]
colocate_async  四卡  [凑齐即停] [训练] [同步] [续写及新请求]
separate_async  两卡  [等待数据] [训练第 1 批] [训练第 2 批]
                两卡  [生成第 1 批] [生成第 2 批] [持续生成…]
```

**容易混淆的地方**

Partial Rollout 允许一条回复跨权重版本。例如前 600 个 token 由 θ₀ 生成，剩下 400 个由 θ₁ 续写。这会引入策略版本滞后（Policy Staleness），与同一份权重在训练引擎和推理引擎中数值计算不同是两种偏差来源。

源码：[共置异步](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_colocate_async.py#L19-L47) · [分离异步](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/ppo/v1/trainer_separate_async.py#L44-L102)

### Q5. 这三种模式分别对应 slime 中的什么？两个框架如何指定？

**要点**

verl 通过 Hydra 配置选择 Trainer 类。当前 slime 使用同一个 `train.py` 入口，以 GPU 分配、采样参数和 Rollout 函数组合出相近的调度行为。两套实现并非逐项等价。

| verl 模式 | slime 对应配置 |
|---|---|
| `sync` | `--colocate` + 默认 Rollout |
| `colocate_async` | `--colocate` + 额外采样 + `--partial-rollout` |
| `separate_async` | 分卡部署 + `generate_rollout_fully_async` |

**例子**

以下是分别添加到 `python train.py`（slime）和 `python3 -m verl.trainer.main_ppo`（verl）的参数片段。省略模型和数据等公共参数。四卡 Run 2 实际使用了同步共置，异步配置仅作源码对照。

#### ① 同步共置

```bash
# slime
--actor-num-nodes 1 --actor-num-gpus-per-node 4 \
--rollout-num-gpus-per-engine 1 --colocate

# verl
trainer.v1.trainer_mode=sync \
trainer.nnodes=1 trainer.n_gpus_per_node=4 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

#### ② 异步共置

```bash
# slime
--actor-num-nodes 1 --actor-num-gpus-per-node 4 \
--rollout-num-gpus-per-engine 1 --colocate \
--rollout-batch-size 64 --n-samples-per-prompt 4 \
--over-sampling-batch-size 128 --partial-rollout

# verl
trainer.v1.trainer_mode=colocate_async \
trainer.v1.colocate_async.watermark_batches=2 \
trainer.nnodes=1 trainer.n_gpus_per_node=4 \
data.train_batch_size=64 actor_rollout_ref.rollout.n=4
```

为什么仅开启 `--partial-rollout` 可能没有收益？如果需要 64 组，也只提交 64 组，在没有过滤或补采时仍要等最后一组。示例中 slime 一次派发 128 组，收齐 64 组供训练，回收未完成组。可用 `--mask-offpolicy-in-partial-rollout` 屏蔽续写前已生成 token 的训练损失。

verl 的 `watermark_batches=2` 表示维持相当于两个训练批次的目标在途规模，即 2 × 64 × 4 = 512 条轨迹。这是后台持续补充的目标量，不能直接当作引擎同时解码的序列数。

#### ③ 分离异步

```bash
# slime，移除 --colocate
--actor-num-nodes 1 --actor-num-gpus-per-node 2 \
--rollout-num-gpus 2 --rollout-num-gpus-per-engine 1 \
--rollout-function-path slime.rollout.fully_async_rollout.generate_rollout_fully_async \
--eval-function-path slime.rollout.sglang_rollout.generate_rollout

# verl，两张训练卡、两张推理卡
trainer.v1.trainer_mode=separate_async \
trainer.v1.separate_async.watermark_batches=2 \
trainer.v1.separate_async.parameter_sync_step=1 \
trainer.nnodes=1 trainer.n_gpus_per_node=2 \
actor_rollout_ref.rollout.nnodes=1 \
actor_rollout_ref.rollout.n_gpus_per_node=2 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
data.train_batch_size=64 \
actor_rollout_ref.actor.ppo_mini_batch_size=64
```

slime 仅移除 `--colocate` 只能把 GPU 分开。若默认采样函数在返回时已无任务运行，训练期间推理卡仍会空闲。`AsyncRolloutWorker` 负责维持后台队列。该版本的 fully-async 入口不支持 evaluation，所以同时指定评测函数。

verl 的 `separate_async` 构造函数要求满足

```python
assert train_batch_size == parameter_sync_step * ppo_mini_batch_size
```

| train_batch_size | parameter_sync_step | ppo_mini_batch_size | 结果 |
|---:|---:|---:|---|
| 64 | 1 | 64 | 满足，沿用原实验每轮一次更新 |
| 64 | 2 | 32 | 满足，每轮两次局部更新 |
| 64 | 4 | 16 | 满足，每轮四次局部更新 |
| 64 | 4 | 64 | 不满足，初始化报错 |

以上按 `ppo_epochs=1` 举例。若沿用默认 `parameter_sync_step=4`，训练端可在一次全局同步周期内从 θ₀ 更新到 θ₄，推理端在同步前仍使用 θ₀。比较调度效率时，应同时核对优化器更新次数。

可对照 slime 的 `slime/utils/arguments.py`、`slime/rollout/sglang_rollout.py`、`slime/rollout/fully_async_rollout.py` 和 `examples/fully_async/`以及 verl 的 [默认配置](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/verl/trainer/config/ppo_trainer.yaml#L277-L310)与[分离异步示例](https://github.com/verl-project/verl/blob/2379abf57dd01fb33583f7611574a8ad65153d3b/tests/special_e2e/run_v1_separate_async.sh#L60-L116)。

### Q6. 为什么 rollout.mode=async，整体训练仍然是 sync？

**要点**

`actor_rollout_ref.rollout.mode` 控制推理引擎如何处理请求，`trainer.v1.trainer_mode` 控制整体训推调度。判断是否存在训推计算重叠，要看训练开始后推理端是否还在生成下一批数据。

**例子**

四卡 Run 2 日志中的两个配置同时生效。

```yaml
actor_rollout_ref:
  rollout:
    mode: async

trainer:
  v1:
    trainer_mode: sync
```

vLLM 可以异步处理多个请求。Trainer 仍会收齐本轮 64 组、共 256 条回答，再更新 Actor、同步推理权重，最后进入下一轮。

slime 的 `train.py` 也能看到类似区别。

```python
rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))
ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
actor_model.update_weights()
```

`async_train()` 异步提交训练任务，外层 `ray.get()` 会等它完成才执行权重同步。函数名中的 async 只能说明局部的调用方式。
