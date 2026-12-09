---
title: chat_template 多轮对话与工具调用拼接原理
date: 2026-12-08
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
