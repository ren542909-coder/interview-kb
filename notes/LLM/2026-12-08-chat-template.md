---
title: chat_template 多轮对话与工具调用拼接原理
date: 2026-12-08
updated: 2026-12-22
category: LLM
tags: [chat_template, Tool Call, SFT]
---

### `chat_template` 是怎么把多轮对话、`<think>` 和 `<tool_call>` 拼成文本的？
- **要点**：
  - `system`：有 `tools` 时自动注入 `<tools>...</tools>` 与调用规范；
  - `assistant`：拼出 `<think>...</think>` + 正文 + `<tool_call>...</tool_call>`；
  - `tool`：包在 `user` 块内并用 `<tool_response>...</tool_response>` 包裹；
  - 推理尾部：`add_generation_prompt=True` 时通过 `open_thinking` 控制补 `<think>\n` 还是补空 `<think>\n\n</think>\n\n` 跳过思考。
- **例子**：
  ```text
  <|im_start|>user
  北京今天天气怎么样？<|im_end|>
  <|im_start|>assistant
  <think>需要调用 get_weather 工具。</think>
  <tool_call>{"name": "get_weather", "arguments": {"city": "北京"}}</tool_call><|im_end|>
  <|im_start|>user
  <tool_response>{"temp": "18°C", "weather": "晴"}</tool_response><|im_end|>
  ```
- **训练衔接**：SFT 只对 `<|im_start|>assistant\n` 到 `<|im_end|>\n` 之间算 loss，其余全 mask 为 `-100`。
- **高频面试追问（大模型后训练｜字节 / 小红书 / 快手方向）**：
  1. **`[面经高频]` 多轮 SFT 训练时 Loss Mask 怎么打？如果把 `user` 和 `tool_response` 也算进 Loss 会怎样？**
     - **答题抓手**：只对 `<|im_start|>assistant\n` 到 `<|im_end|>\n` 计算交叉熵，其余（system / user / `<tool_response>`）全设 `-100`；否则模型会去拟合用户提问和外部工具返回值（甚至学会自己编造工具返回），严重损害指令遵循与多轮 Agent 稳定性。
  2. **`[面经高频]` 训练一个支持 Tool Call 的模型，除了 `chat_template` 拼接，推理和 RL 阶段还有哪些常见坑？**
     - **答题抓手**：① 训推模板必须 100% 对齐（特别是 `enable_thinking` 在 prompt 末尾是否自带 `<think>\n`——若带了则输出里没有开标签 `<think>`，RL reward 剥离思考块时必须兼容，否则会误把 CoT 当正文打分）；② 线上 Tool Call 易出非法 JSON，常用语法约束解码（Guided Decoding / SGLang Compressed FSM）兜底。
