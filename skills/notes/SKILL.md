---
name: notes
description: >-
  Save focused interview and foundational knowledge notes from the current
  conversation into ~/interview-kb/notes/ and refresh the static docs manifest.
  Use when the user invokes /notes or asks to save/archive discussed questions
  to their interview notes webpage.
---

# `/notes` — 面试与基础积累笔记归档

将当前对话中用户**实际提问并讨论过**的知识点，按精简统一模板归档到 `~/interview-kb/notes/`，并刷新网页索引。

## 核心原则

1. **绝不擅自起标题**：每次触发 `/notes` 必须先让用户自行输入 `title`（除非用户已在指令中明确给出标题，例如 `/notes chat_template 拼接原理`）。
2. **只记用户提问并讨论过的内容**：不要写泛泛的大段背景综述，只针对对话里实际提问并讨论的条目做精炼总结。
3. **着重保留疑问与例子**：对用户在对话中追问、卡壳或容易混淆的地方做着重讲解，务必附上讲解时用到的具体例子。
4. **单一数据源、无多余备份**：正文只保存在单个 `.md` 文件中；不额外保存 JSON 正文副本或历史备份文件。

## 执行步骤

### 第 1 步：梳理候选问题并请用户确认
先扫描当前对话，列出用户实际提问并讨论过的核心问题（如 `Q1`、`Q2`、…），简洁询问用户：
1. **保存标题（`title`）**：请用户输入本次要保存的标题；
2. **保留范围**：默认列出 `Q1 / Q2 / ...`，让用户确认保留哪些条目（如“只留 Q2”或“全留”）；如果与已有笔记同主题，询问是直接合并更新原文件还是新建；
3. **分类（`category`）**：给出建议分类供确认，固定 4 选 1：
   - `传统算法`
   - `LLM`
   - `系统与工程`
   - `基础`

> 等待用户回复确认后再写入文件。

### 第 2 步：按统一模板写入 Markdown
- **目录与命名**：`~/interview-kb/notes/<分类>/<YYYY-MM-DD>-<简短英文或拼音slug>.md`
  - 若更新已有笔记，直接编辑原 `.md` 并在 Frontmatter 中补充/更新 `updated: YYYY-MM-DD`。
- **模板格式**：

```markdown
---
title: <用户输入的标题>
date: YYYY-MM-DD
category: <传统算法 | LLM | 系统与工程 | 基础>
tags: [标签1, 标签2, 标签3]
---

### <用户提问的问题>
- **要点**：
  - <精炼结论与关键细节；如有用户追问的卡点，在此着重讲清>
- **例子**：
  <保留讲解时用到的具体代码、输入输出或场景示例>
- **衔接点**（可选，仅在讨论涉及上下游或面试延伸时保留）：
  <一句话说明衔接关系>
```

### 第 3 步：刷新网页索引
运行索引生成脚本（只提取 Frontmatter 元数据到 `notes/manifest.json`，不复制正文）：

```bash
python3 ~/interview-kb/scripts/build_index.py
```

### 第 4 步：汇报与同步提示
- 向用户反馈保存的文件路径（可点击链接）和本次保留的条目摘要。
- 如果 `~/interview-kb` 已配置 git remote（如 GitHub Pages），询问是否需要 `git add / commit / push` 同步到线上供手机查看（未经确认不自动 push）。
