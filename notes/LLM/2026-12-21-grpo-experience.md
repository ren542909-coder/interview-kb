---
title: grpo经验
date: 2026-12-21
category: LLM
tags: [GRPO, reward, advantage, log_probs, policy_loss]
---

### Q1：reward、advantage 和 token-level loss 分别是什么关系？
- **要点**：
  - `reward` 评价整条回答，`advantage` 表示这条回答相对同组回答的好坏，`loss_mask` 决定哪些 token 参与训练。
  - 同一个 prompt 会采样多个回答。slime 先对同组 reward 做处理，再把处理后的结果作为 GRPO 的 advantage。
  - 对于一条回答，reward 通常是一个标量，但 policy loss 在 token 级计算，因此同一个 advantage 会扩展到这条回答的有效 response token。
  - 正 advantage 的回答整体被鼓励，负 advantage 的回答整体被压低，`loss_mask=0` 的 token 不参与梯度。
  - GRPO 通常没有为每个 token 单独分配 verifier reward，因此 token 级信用分配比较粗。
- **例子**：
  同一个 prompt 的四个回答得到 reward `[1.00, 0.67, 0.33, 0.00]`。均值为 `0.50` 时，减均值后得到 `[+0.50, +0.17, -0.17, -0.50]`。某条回答的 advantage 为 `+0.50`，且 `loss_mask=[1,1,1,0]`，对应的 token-level advantage 可以理解为 `[0.50, 0.50, 0.50, 0]`。
- **衔接点**：
  reward 经过组内处理得到 advantage，advantage 再进入 ratio-based policy loss。

### Q2：`rollout_log_probs`、`log_probs` 和 `old_log_probs` 有什么区别？
- **要点**：
  - `rollout_log_probs` 来自 SGLang rollout 阶段，表示模型生成回答时对每个 response token 的 log probability。
  - `log_probs` 来自训练阶段的 Megatron actor。训练时不重新自由生成，而是把 prompt 和已有 response 输入模型，通过 teacher forcing 重新计算当前 actor 对这些 token 的概率。
  - `old_log_probs` 不是 Sample 中固定存在的独立字段，而是 policy loss 选择的旧策略概率。
  - 启用 `use_rollout_logprobs` 时，`old_log_probs = rollout_log_probs`。未启用时，通常使用 `batch["log_probs"]`，即训练侧保存的更新前 actor log probability。
- **例子**：
  SGLang 生成时保存的 token log probabilities 可以是 `[-0.8, -1.2, -0.5]`。训练时 Megatron 对同一组 response token 重新计算出当前 `log_probs`。前者是生成时的概率记录，后者是当前训练模型的重新评估结果。
- **衔接点**：
  `old_log_probs` 是 ratio 的分母，`ref_log_probs` 则服务于 reference KL，二者用途不同。

### Q3：两种情况下 policy loss 如何计算？
- **要点**：
  - policy loss 先比较当前 actor 和旧策略对同一个 response token 的概率。
  - ratio 为 `exp(current_log_prob - old_log_prob)`，等价于 `当前策略概率 / 旧策略概率`。
  - 使用 `rollout_log_probs` 时，比较的是当前 Megatron actor 和 SGLang 生成时的策略。
  - 不使用 `rollout_log_probs` 时，比较的是当前 Megatron actor 和更新前的 Megatron actor。
  - ratio 再与 advantage 结合，经过 PPO/GRPO clipping 得到 policy loss。正 advantage 鼓励提高回答概率，负 advantage 抑制提高回答概率。
  - 你的当前 Run 3 脚本没有显式设置 `--use-rollout-logprobs`，因此 policy loss 默认更接近“当前 actor 对比更新前 actor”的路径。`rollout_log_probs` 仍可用于 mismatch 诊断和其他 off-policy 处理。
- **例子**：
  旧策略概率为 `0.50`，当前 actor 概率为 `0.60`，则 `ratio=1.20`。如果 advantage 为正，模型会倾向于继续提高该 token 的概率。如果 ratio 超过设定上限，clip 会限制继续增大的收益。
- **衔接点**：
  单轮严格 on-policy 更新时 ratio 通常接近 1，多次使用同一批数据更新时 ratio 才会逐渐偏离 1 并触发更多 clipping。

### Q4：GRPO loss 是不是把 logits 和 labels 相减？
- **要点**：
  - GRPO 不是 SFT 的交叉熵流程。它没有人工提供的正确答案 labels。
  - response token ID 用来从 logits 中取出模型对已采样 token 的 log probability。它们相当于模型采取的动作，不是人工标注的正确答案。
  - GRPO 的主要监督信号来自 `reward → advantage`，核心形式是 `policy_loss ≈ -ratio × advantage`，再用 `loss_mask` 排除不参与训练的 token。
  - 因此，GRPO 不是把 logits 与 labels 做简单相减，而是用当前策略和旧策略的概率比，再根据回答好坏调整策略。
- **例子**：
  模型自己采样出“今天天气很好”。如果 verifier 判断这条回答较好，advantage 为正，loss 会鼓励提高这条回答中有效 response token 的概率。如果回答较差，advantage 为负，loss 会抑制这些 token 的概率。
- **衔接点**：
  SFT 依赖人工或蒸馏 labels，GRPO 依赖模型采样、verifier/reward 和组内相对优势。
