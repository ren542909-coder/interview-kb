---
title: slime框架流程
date: 2026-12-24
updated: 2026-12-24
category: LLM
tags: [slime, GRPO, SGLang, Rollout, Reward, Megatron, Ray]
---

## 第一节 slime 框架下 GRPO 的 Rollout 采样与训练数据构建全流程

### Q1. RolloutManager 如何组织一轮 On-policy 训练？

以官方后训练版 Qwen3.5-0.8B、单机四卡、同步 GRPO 为例。沿着一道题看三次变化，先由一个问题产生四条回答，再由四个分数得到四个相对优势，最后把每条回答的优势分给它的生成 token。

```text
train.py → RolloutManager.generate(rollout_id)
  └─ generate_rollout_async 调用 DataSource.get_samples
       64 个问题 × 每题 4 个 Sample
                 ↓
           SGLang Router
        ↙      ↓      ↓      ↘
    Engine0 Engine1 Engine2 Engine3
        ↘      ↓      ↓      ↙
      单条生成完成 → slime 规则打分
                 ↓
      收齐 64 组 → 按组整理 → 展平
                 ↓
      BatchBuilder → 组内标准化 → 按 DP 切分
                 ↓
      Ray Object Store → Megatron Actor
                 ↓
      计算损失 → 更新参数 → update_weights()
                 ↓
      SGLang 使用同步后的新权重进入下一轮
```

- **要点**：RolloutManager 持有数据源、采样函数和 BatchBuilder。训练主进程通过 `ray.get(rollout_manager.generate.remote(rollout_id))` 等待本轮数据就绪，拿到分片引用。
- **例子**：第 100 轮用当前策略采样，训练更新后再将权重同步给推理引擎。参数更新与权重同步是两个动作。同步流程减少策略滞后，但仍可能存在跨框架数值差异。
- **规模**：`rollout_batch_size=64`、`n_samples_per_prompt=4`、`global_batch_size=256`，每轮一次优化器更新。400 轮共 25,600 个问题位置、102,400 条训练回答，未计额外补采和评测。重复问题也占位置。

### Q2. DataSource 为什么把同一道题复制四份？

- **要点**：`messages` 经 Chat Template 变成模型输入，本实验关闭思考模式。评分器从 `metadata` 读取约束 ID、参数和数据划分。模型只看到模板渲染后的输入。
- **例子**：假设题目要求“用英文介绍人工智能，恰好写三句话，并包含 machine learning”。同一题复制四次，初始回答为空。四个 Sample 共用一个 `group_index`，各有独立的 `index`。

```text
group_index=0   index=0,1,2,3   问题 A → 四次作答
group_index=1   index=4,5,6,7   问题 B → 四次作答
```

GRPO 用同题回答的平均表现作基线，避免直接比较不同难度的问题。这里的 4 是组大小，与 GPU 数量独立。

### Q3. generate_rollout 如何并发收集回答？

```text
generate_rollout
  → generate_rollout_async          控制目标组数、过滤与补采
  → state.submit_generate_tasks     创建异步任务
  → generate_and_rm_group           管理同一道题的四条回答
  → generate_and_rm                 单条回答的生成与打分
  → generate                        请求 Router 的 /generate
```

- **要点**：默认逐条打分，单条生成结束即可调用 `async_rm`。组任务等待四条回答完成，外层优先处理已完成的组。启用组级 Reward 时打分时机不同。
- **例子**：B 题先完成可以先收集。默认路径在返回前按索引整理组，RolloutManager 随后展平。后续按连续四条做标准化，若提前把 256 条回答随机打散，就会拿不同题的分数算同一个基线。

### Q4. Temperature、Top-p 如何影响有效学习信号？

- **要点**：训练用 `temperature=0.8`、`top_p=0.95`。先按 `softmax(logits / T)` 调整概率，再保留累计概率达到阈值的高概率候选集合，重新归一化后采样。
- **例子**：假设温度调整后前四个候选概率是 0.40、0.30、0.20、0.07。前三个累计 0.90，需加入第四个才达到 0.97。四次采样可能走向不同回答，也可能重复。
- **判断**：过于保守可能四次同答，过于随机可能四次全错。真正决定组内信号的是奖励差异。四条措辞不同的回答若全得 0，仍没有相对优势。

### Q5. SGLang

#### Router 和 Engine 各做什么？

`--rollout-num-gpus-per-engine 1` 在四卡上对应四个单卡推理引擎，每个持有完整模型。Router 将请求分发给 Engine。同组四条回答可落在同一引擎，也可分散到多个引擎。256 个请求无需恰好每卡 64 个。

- **Prefill**：处理完整 Prompt，建立 KV Cache 等状态，得到用于采样首个 token 的分布。
- **Decode**：借助已有状态逐步生成，直到停止或达到本实验的 2048 token 上限。长尾回答会延迟整组完成。
- **返回值**：slime 将生成结果记录到 Sample，包括回答文本、token IDs、回答长度、结束状态和采样对数概率。当前 Top-p 路径还请求候选 token 信息，供训练端对齐概率计算。

#### 为什么只保存回答文本还不够？

以下为简化示例，数字不代表真实分词结果。

```python
sample.tokens = [100, 101, 102, 203, 305, 407, 509]
sample.response_length = 4
sample.rollout_log_probs = [-0.21, -0.05, -0.62, -0.12]
```

前三个 token 是输入，后四个是模型动作。每个对数概率对应一个已选动作。诊断训推差异时，要在相同权重、前缀、token 和采样口径下比较 SGLang 与 Megatron。可检查 `train/train_rollout_logprob_abs_diff`。Actor 与参考模型之间的 `kl_loss` 衡量另一件事。

### Q6. Reward Function 怎么把约束转换成分数？

训练使用 `if_multi_constraint.compute_reward`。规则逐条验证，基础分为满足约束数除以总约束数，之后应用短回答护栏。IFBench 评测要求全部通过，采用官方 strict 0/1。

**例子**：沿用 Q2 的题目，以下为假设回答，按句号划分句子。

| 回答 | 原文 | 三句 | 关键词 | 训练基础分 |
|---|---|---|---|---:|
| A | Artificial intelligence enables computers to perform complex tasks. It includes machine learning and other computational techniques. These technologies are widely used in healthcare and education. | ✓ | ✓ | 1 |
| B | Artificial intelligence enables computers to perform complex tasks. It helps people solve difficult problems. It has many practical applications. | ✓ | ✗ | 0.5 |
| C | Artificial intelligence includes machine learning and helps computers solve a wide variety of complex real-world problems. | ✗ | ✓ | 0.5 |
| D | Computers can perform various complex tasks that traditionally require human intelligence and reasoning abilities. | ✗ | ✗ | 0 |

如果五个约束分别满足 4、3、2、1 个，strict 得到全零，ratio 得到 `[0.8, 0.6, 0.4, 0.2]`。部分分能缓解奖励稀疏，也可能鼓励模型只完成简单约束。

**Reward Hacking**：若验证器只检查“不能出现字母 e”，回答 `1` 也可通过。训练时，对于没有短答豁免且得分为正的回答，词数小于 15 **且**字符数小于 60 才把分数乘以 0.1。评测不使用这条护栏。

### Q7. BatchBuilder 如何标准化奖励？为什么惩罚可能失效？

`_post_process_rewards` 将正常满批的 256 个分数重排成 64 × 4，逐行计算。当前默认使用样本标准差。

```python
r = rewards.reshape(-1, 4)
centered = r - r.mean(dim=-1, keepdim=True)
normalized = centered / (centered.std(dim=-1, keepdim=True) + 1e-6)
```

**例子**：Q6 的均值为 0.5，样本标准差约 0.4082。

| 回答 | 原始奖励 | 减均值 | 标准化后 | 直接策略梯度方向 |
|---|---:|---:|---:|---|
| A | 1 | 0.5 | 1.225 | 鼓励 |
| B | 0.5 | 0 | 0 | 无 |
| C | 0.5 | 0 | 0 | 无 |
| D | 0 | -0.5 | -1.225 | 抑制 |

**容易忽略的反例**：假设只有作弊回答得分。忽略极小的稳定项，以下两组的相对优势几乎相同。

```text
[1.0, 0, 0, 0] → [1.5, -0.5, -0.5, -0.5]
[0.1, 0, 0, 0] → [1.5, -0.5, -0.5, -0.5]
```

当另一个正常回答得 0.5 分时，惩罚后的组变成 `[0.1, 0.5, 0, 0]`，均值 0.15，作弊回答才落到均值以下。设计奖励时要检查标准化后的方向和幅度。

**Zero Std**：全对、全错或全得相同部分分时，组内优势全零，独立 KL 损失仍可能产生梯度。假设 84.4% 的组为零方差，64 组中约 10 组有奖励差异。统计时还应分开看全对和全错。

### Q8. 一个回答只有一个分数，如何训练每个 token？

| 字段 | 用途 |
|---|---|
| `tokens` | Prompt 与 Response 拼接后的 token IDs |
| `response_lengths` | 定位每条回答的生成部分 |
| `raw_reward` | 评分器返回的分数，训练护栏已生效 |
| `rewards` | 本配置下组内标准化后的分数 |
| `loss_masks` | 指定参与损失计算的回答位置 |
| `rollout_log_probs` | 采样引擎返回的逐 token 对数概率 |

**例子**：模型看到“1 + 1 等于多少？”，生成“答案是 2。”。Prompt 提供条件，直接策略损失作用于回答。假设回答分为四个 token，优势为 1.225。

```text
回答 token       答案     是      2      。
loss_mask          1      1      1      1
advantage      1.225  1.225  1.225  1.225
```

BatchBuilder 默认只为回答部分保存掩码。Megatron 的 `get_grpo_returns` 把标量奖励广播到各回答位置，再用作优势。若 500 token 的回答仅在最后漏掉关键词，全部有效位置仍共享同一个优势。这就是信用分配（Credit Assignment）的难点。

### Q9. 为什么先做组内标准化，再切分给四张训练卡？

组内统计需要同题四条回答。优势计算所需的组内统计完成后，同组回答可以分到不同训练卡。当前 TP、PP、CP 均为 1，四卡对应 DP=4。

- **分片**：`split_by_dp` 根据训练并行配置和序列长度安排分片。各分片经 `ray.put` 写入 Object Store，训练进程通过引用取数。
- **动态批次**：若回答分别长 50、300、1800、2048 tokens，按条数均分仍可能负载失衡。动态微批次还要计入 Prompt 长度，按每卡 4096 token 预算安排，再累积梯度。
- **易混点**：2048 是单条回答的生成上限，4096 是训练微批次预算，256 是一次全局更新的样本数。

### Q10. GRPO 公式中的量分别从哪里来？

```text
x            ← DataSource 的问题
y_i          ← SGLang 采样的第 i 条回答
R_i          ← Reward Function 的分数
A_i          ← 组内标准化后广播到回答 token 的优势
ratio_t      = exp(log_prob_t - old_log_prob_t)
policy_loss  = -min(ratio_t × A_i, clip(ratio_t, 0.8, 1.28) × A_i)
```

上式为本实验单个有效 token 的策略损失，之后按掩码归约并加入独立 KL 损失。当前脚本没有开启 `--use-rollout-logprobs`，旧策略概率默认来自 Megatron 一侧。满足单步复用条件时，可以用当前前向概率的 `detach()` 作为旧概率。

**例子**：假设 SGLang 采样概率为 0.30，Megatron 更新前与当前概率均为 0.24。训练比率为 1，相对采样概率的比率为 0.8。训练比率接近 1 不能证明训推完全一致。即使比率等于 1，分母停止梯度，分子仍可反传。

### Q11. 后训练算法工程师如何从实验现象定位问题？

| 观察到的现象 | 优先检查 |
|---|---|
| 大量回答只有 `1` | 用空壳回答探测规则漏洞，再看组内优势是否仍为正 |
| 训练分升高但 strict 下降 | 分约束通过率、部分得分与全部满足之间的差距 |
| 零方差组占比高 | 区分全对、全错、同分，检查难度和生成多样性 |
| 回复越来越长或 CoT 大量截断 | 长度分布、停止条件、思考闭合率和奖励偏好 |
| KL 持续上升 | 检查参考策略、学习率和 KL 权重，不能仅凭曲线判定原因 |
| 训推概率差异大 | 同步权重、温度、Top-p 候选集合、计算精度 |
| GPU 利用率低 | 并发请求、长尾回答、动态微批次负载 |

**源码阅读顺序**（相对 slime 仓库根目录）

1. `train.py` → `slime/ray/rollout.py`，跟踪采样、训练和权重同步的顺序。
2. `slime/data/data_source.py` → `slime/rollout/sglang_rollout.py`，跟踪一个问题如何变成一组回答。
3. `slime/rollout/rm_hub/if_multi_constraint.py` → `slime/data/batch_builder.py`，手算一组奖励并核对切分前的数据。
4. `slime/backends/megatron_utils/actor.py`、`slime/utils/ppo_utils.py` 和 `slime/backends/megatron_utils/loss.py`，追踪旧概率、优势广播和策略损失。

## 第二节 Actor 与 Reference 的权重如何流动

### Q12. Actor 和 Reference 是同一个模型吗？

**从头训练时，两者从同一份 Qwen3.5-0.8B 权重出发。每个 Megatron 训练进程复用一个模型实例，CPU 锁页内存里分别保存 `actor` 和 `ref` 两份权重。** GPU 上需要哪个角色，就把对应权重复制到同一组模型参数中。

以 Run 2 为例，`--load "$LOAD"` 默认加载原始模型，`--ref-load "$MODEL"` 也指向它。初始化时，Megatron 先备份 Actor，再加载并备份 Reference，最后恢复 Actor。未设置 `--ref-update-interval`，所以 Reference 始终保留初始权重 θ₀。若从训练 checkpoint 恢复，Actor 可从已更新的权重继续训练。

| 角色 | 做什么 | 权重如何变化 |
|---|---|---|
| SGLang 中的 Actor 推理副本 | 生成回答，记录采样概率，执行评测 | 首轮采样前及每轮训练后接收 Actor 权重 |
| Megatron 中的 Actor | 计算损失、反向传播 | 优化器更新，随后刷新 CPU 的 `actor` 备份 |
| Megatron 中的 Reference | 对同一批回答做前向计算，提供 KL 参考概率 | 每轮从 CPU 的 `ref` 备份恢复 θ₀ |

四张卡通过 `--colocate` 共用。采样时运行四个单卡 SGLang 引擎，训练时 Megatron 使用四卡数据并行。Reference 无需单独占用一组 GPU，代价是每轮多做一次参考前向计算，并在 CPU 和 GPU 间复制权重。

### Q13. 从第 100 次更新到第 101 次更新，权重和回答分别流向哪里？

用 θ₁₀₀ 表示已经更新 100 次的 Actor 权重。接着第一节的例子，64 道题各生成 4 条回答，共 256 条。下表追踪其中一轮同步训练。

| 阶段 | GPU 上执行的操作 | 留给下一步的结果 |
|---|---|---|
| ① 采样 | SGLang 用 θ₁₀₀ 生成回答，规则验证器打分 | 回答 token、`rollout_log_probs`、奖励和掩码 |
| ② 交接显存 | SGLang 卸载，Megatron 通过 `wake_up()` 恢复 Actor | 训练端拿到同一批回答，CPU 仍保留 θ₁₀₀ 和 θ₀ |
| ③ 参考前向 | `_switch_model("ref")` 用 θ₀ 覆盖 GPU 上的 θ₁₀₀，计算已有回答的逐 token 对数概率 | `ref_log_probs` 留在训练批次中 |
| ④ 恢复 Actor | `_switch_model("actor")` 从 CPU 恢复 θ₁₀₀，计算优势和策略损失，结合参考概率计算 KL | 得到可反向传播的总损失 |
| ⑤ 更新 | `optimizer.step()` 将 Actor 从 θ₁₀₀ 更新到 θ₁₀₁ | 此刻 GPU 上的 Actor 已更新，CPU 备份和推理端尚未刷新 |
| ⑥ 备份 | `weights_backuper.backup("actor")` 将 θ₁₀₁ 复制回 CPU，训练端随后卸载 | CPU 保存 Actor θ₁₀₁ 和 Reference θ₀ |
| ⑦ 同步 | 恢复 SGLang 权重存储，`actor_model.update_weights()` 同步 θ₁₀₁，再恢复 KV Cache | 周期评测和下一轮采样使用 θ₁₀₁ |

**为什么 GPU 上的权重可以来回覆盖？** 切到 Reference 时，CPU 还保存着 Actor 的完整权重。切回 Actor 时，训练批次已经保存了 Reference 的计算结果。计算 KL 只需读取这些概率，两个模型无需同时驻留显存。

**例子**　假设 SGLang 生成了 `AI changes our daily lives.`。为便于说明，假设每个单词是一个 token。在相同的题目和前缀 `AI` 下，Reference 给已生成的 `changes` 的概率为 0.30，Actor 给它的概率为 0.50。两边记录相应的对数概率，用于估计 KL。Reference 不另写一份答案，回答是否满足五词约束由规则验证器判断。

### Q14. 旧策略、Reference 和当前 Actor 分别参与哪一项损失？

第一节 Q10 中的策略比率和这里的 KL 项使用不同的比较对象。

```text
策略比率 = exp(log_probs - old_log_probs)
KL 估计  = compute_approx_kl(log_probs, ref_log_probs, ...)
Run 2 总损失 = policy_loss + 0.02 × kl_loss
```

- **旧策略**提供本轮更新前的概率，随轮次变化。满足单步复用条件时，Megatron 可直接对当前前向结果调用 `detach()` 得到旧概率，无需再常驻一份旧模型。
- **Reference** 提供初始模型的概率。脚本中的 `--kl-coef 0` 关闭奖励中的 KL 惩罚，`--use-kl-loss` 仍会把独立 KL 项加入损失。
- **当前 Actor** 接收梯度。即使每次更新幅度很小，多轮累积后也可能逐渐偏离固定的 Reference。

**源码阅读顺序**　从 `train.py` 看采样、训练和同步顺序，再到 `slime/backends/megatron_utils/actor.py` 查找 `_switch_model` 和 `backup("actor")`。权重复制在 `slime/utils/tensor_backper.py`，KL 计算在 `slime/backends/megatron_utils/loss.py`。
