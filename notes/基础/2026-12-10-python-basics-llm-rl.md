---
title: "Python 基础语法学习笔记：面向 LLM RL 算法工程"
date: 2026-12-10
updated: 2026-12-22
category: 基础
tags: [Python, LLM RL, 基础语法]
---

## 1. List（列表）

List 是 Python 中最常用的数据结构之一，用于存储多个元素。

### 1.1 创建列表

```python
rewards = [0.9, 0.8, 0.7, 1.0]
names = ["Alice", "Bob", "Charlie"]
mixed = [1, "hello", 3.14, True]
```

### 1.2 访问元素

```python
rewards = [0.9, 0.8, 0.7, 1.0]

print(rewards[0])   # 0.9
print(rewards[1])   # 0.8
print(rewards[-1])  # 1.0
```

注意：Python 列表索引从 0 开始，负数索引表示从末尾开始访问。

### 1.3 修改元素

```python
rewards = [0.9, 0.8, 0.7]

rewards[0] = 1.0
print(rewards)  # [1.0, 0.8, 0.7]
```

### 1.4 添加和删除元素

```python
rewards = [0.9, 0.8]

rewards.append(1.0)  # 添加元素
rewards.remove(0.8)  # 删除指定值

print(rewards)  # [0.9, 1.0]
```

### 1.5 常用操作

```python
rewards = [0.9, 0.8, 0.7, 1.0]

print(len(rewards))  # 列表长度：4
print(sum(rewards))  # 元素求和
print(max(rewards))  # 最大值
print(min(rewards))  # 最小值
print(rewards[:2])   # 前两个元素
```

在 RL 训练中，List 经常用于存储一批 Prompt、模型生成的 Response、Reward 等数据。

---

## 2. Dict（字典）

Dict 用于存储 Key-Value（键值对），适合表示一条结构化训练数据。

### 2.1 创建字典

```python
sample = {
    "prompt": "What is 2 + 2?",
    "response": "The answer is 4",
    "reward": 1.0
}
```

### 2.2 访问 Value

```python
print(sample["prompt"])
print(sample["response"])
print(sample["reward"])
```

也可以使用 `get()`：

```python
print(sample.get("reward"))
print(sample.get("advantage", 0.0))
```

如果 Key 不存在，`get()` 可以返回指定的默认值，而不会直接报错。

### 2.3 修改和添加元素

```python
sample["reward"] = 0.8
sample["advantage"] = 0.5
```

### 2.4 删除元素

```python
del sample["response"]
```

### 2.5 判断 Key 是否存在

```python
if "reward" in sample:
    print("Reward exists")
```

在训练框架中，Dict 经常用于保存训练配置、样本信息和训练指标。

---

## 3. List 和 Dict 嵌套

真实工程中经常使用 List[Dict] 表示一批训练样本。

```python
samples = [
    {
        "prompt": "What is 2 + 2?",
        "response": "4",
        "reward": 1.0
    },
    {
        "prompt": "What is 3 + 3?",
        "response": "6",
        "reward": 1.0
    },
    {
        "prompt": "What is 4 + 4?",
        "response": "9",
        "reward": 0.0
    }
]
```

访问第二条数据：

```python
print(samples[1])
```

访问第二条数据的 Reward：

```python
print(samples[1]["reward"])
```

遍历所有数据：

```python
for sample in samples:
    print(sample["prompt"])
    print(sample["reward"])
```

在 LLM RL 训练中，可以把每个 Dict 看成一条训练样本，而外层 List 表示一个 Batch。

注意：这只是 Python 层面的简化数据结构。真实的 verl 还会使用 Tensor、DataProto 等结构管理批量数据。

---

## 4. Tuple（元组）

Tuple 与 List 类似，也可以存储多个元素，但创建后不能直接修改。

```python
shape = (32, 128)

batch_size = shape[0]
seq_length = shape[1]
```

Tuple 常用于表示固定结构，例如：

- Tensor Shape
- 函数返回的多个结果
- 固定配置参数

例如：

```python
def calculate(a, b):
    return a + b, a * b

result = calculate(2, 3)

print(result)  # (5, 6)
```

---

## 5. Set（集合）

Set 用于存储不重复的元素。

```python
ids = {1, 2, 3, 3, 4}

print(ids)  # 包含 1、2、3、4，集合的遍历顺序没有保证
```

常见操作：

```python
ids.add(5)
ids.remove(2)

print(ids)
```

判断元素是否存在：

```python
if 3 in ids:
    print("Exists")
```

常见用途是去重、集合交集和并集。

---

## 6. 条件判断：if / elif / else

条件判断用于根据不同条件执行不同代码。

```python
reward = 0.85

if reward >= 0.9:
    print("Excellent")
elif reward >= 0.8:
    print("Good")
else:
    print("Bad")
```

### 6.1 比较运算符

| 运算符 | 含义 |
|---|---|
| `==` | 等于 |
| `!=` | 不等于 |
| `>` | 大于 |
| `<` | 小于 |
| `>=` | 大于等于 |
| `<=` | 小于等于 |

### 6.2 逻辑运算符

```python
reward = 0.9
length = 100

if reward >= 0.8 and length > 50:
    print("Keep sample")
```

| 运算符 | 含义 |
|---|---|
| `and` | 并且 |
| `or` | 或者 |
| `not` | 取反 |

---

## 7. 循环：for / while

### 7.1 for 循环

```python
rewards = [0.9, 0.8, 0.7]

for reward in rewards:
    print(reward)
```

用于依次遍历列表中的元素。

### 7.2 range()

```python
for i in range(5):
    print(i)
```

输出：

```text
0
1
2
3
4
```

### 7.3 enumerate()

当需要同时获取索引和元素时，使用 `enumerate()`。

```python
rewards = [0.9, 0.8, 0.7]

for index, reward in enumerate(rewards):
    print(index, reward)
```

### 7.4 zip()

同时遍历两个列表：

```python
responses = ["4", "6", "8"]
answers = ["4", "6", "8"]

for response, answer in zip(responses, answers):
    print(response, answer)
```

`zip()` 会将两个列表中相同位置的元素配对。

注意：如果两个列表长度不同，默认只遍历到较短列表结束的位置。

### 7.5 while 循环

```python
step = 0

while step < 5:
    print(step)
    step += 1
```

只要条件成立，就会继续执行。

### 7.6 break 和 continue

```python
for i in range(10):

    if i == 5:
        break

    print(i)
```

`break`：直接结束当前循环。

```python
for i in range(5):

    if i == 2:
        continue

    print(i)
```

`continue`：跳过当前这次循环，进入下一次循环。

---

## 8. 函数：def / return

函数用于封装一段可重复执行的代码。

### 8.1 定义函数

```python
def calculate_reward(response, answer):

    if answer in response:
        return 1.0

    return 0.0
```

调用函数：

```python
reward = calculate_reward("The answer is 4", "4")

print(reward)
```

### 8.2 参数和返回值

```python
def add(a, b):
    result = a + b
    return result

value = add(2, 3)
```

- `a`、`b`：函数参数。
- `result`：局部变量。
- `return`：将计算结果返回给调用者。

### 8.3 默认参数

```python
def train(model, learning_rate=1e-4):
    print(learning_rate)

train("model_a")
train("model_b", learning_rate=1e-5)
```

如果没有传入 `learning_rate`，就使用默认值。

### 8.4 *args

`*args` 用于接收任意数量的位置参数。

```python
def add_all(*args):
    return sum(args)

print(add_all(1, 2, 3, 4))
```

### 8.5 **kwargs

`**kwargs` 用于接收任意数量的关键字参数。

```python
def train(**kwargs):
    print(kwargs)

train(
    learning_rate=1e-4,
    batch_size=32,
    epochs=10
)
```

输出是一个 Dict：

```python
{
    "learning_rate": 0.0001,
    "batch_size": 32,
    "epochs": 10
}
```

### 8.6 使用 ** 解包字典

```python
config = {
    "learning_rate": 1e-4,
    "batch_size": 32
}

def train(learning_rate, batch_size):
    print(learning_rate, batch_size)

train(**config)
```

这相当于：

```python
train(
    learning_rate=1e-4,
    batch_size=32
)
```

在 verl 和 slime 中，经常会遇到使用配置字典传递参数的写法。

---

## 9. List Comprehension（列表推导式）

列表推导式是一种简洁的列表创建方式。

### 9.1 基本语法

```python
new_list = [表达式 for 元素 in 原列表 if 条件]
```

### 9.2 示例：筛选 Reward

```python
rewards = [0.3, 0.9, 0.7, 1.0, 0.5]

high_rewards = [
    reward
    for reward in rewards
    if reward >= 0.8
]

print(high_rewards)
```

输出：

```text
[0.9, 1.0]
```

等价于：

```python
high_rewards = []

for reward in rewards:
    if reward >= 0.8:
        high_rewards.append(reward)
```

### 9.3 示例：提取所有样本的 Reward

```python
samples = [
    {"response": "A", "reward": 0.9},
    {"response": "B", "reward": 0.7},
    {"response": "C", "reward": 1.0}
]

rewards = [
    sample["reward"]
    for sample in samples
]
```

### 9.4 示例：筛选训练样本

```python
high_reward_samples = [
    sample
    for sample in samples
    if sample["reward"] >= 0.8
]
```

在数据预处理和训练样本过滤中非常常见。

---

## 10. 字符串处理

字符串用于处理 Prompt、Response、日志和文本数据。

### 10.1 字符串定义

```python
prompt = "What is 2 + 2?"
response = "The answer is 4"
```

### 10.2 字符串拼接

```python
text = "Hello" + " " + "World"
```

### 10.3 f-string

```python
reward = 0.95
step = 100

print(f"Step: {step}, Reward: {reward}")
```

推荐使用 f-string 拼接变量。

### 10.4 常见字符串方法

```python
text = "  Hello World  "

print(text.strip())             # 去掉首尾空格
print(text.upper())             # 转大写
print(text.lower())             # 转小写
print(text.replace("World", "Python"))
print(text.split())             # 按空白字符切分
```

### 10.5 正则表达式 re

```python
import re

text = "The final answer is 42"

result = re.findall(r"\d+", text)

print(result)  # ['42']
```

`re.findall()` 可以查找符合正则表达式的内容。

在 RL 任务中，如果需要从模型回答中提取答案，可以使用字符串处理或正则表达式。

### 正则表达式如何提取回答中的数字？

- **要点**
  - 正则表达式描述待查找的文字模式。`re` 是 Python 标准库模块。`re.search()` 返回第一处匹配对应的对象，找不到时返回 `None`。
  - `\s*` 匹配零个或多个空白字符。`\d+` 匹配一串连续数字。`(\d+)` 把数字存为第一个捕获组。`group(0)` 取整段匹配，`group(1)` 取第一个捕获组，结果为字符串。
  - `re.IGNORECASE` 忽略字母大小写，因此 `answer is:` 也能匹配 `Answer is:` 和 `ANSWER IS:`。若写成 `\s\*`，它会匹配一个空白字符和一个字面星号，例如 `answer is: *42`。
- **例子**

```python
import re

response = "The Answer is:   42 and 7"
match = re.search(r"answer is:\s*(\d+)", response, re.IGNORECASE)
if match:
    print(match.group(0))  # Answer is:   42
    print(match.group(1))  # 42

print(re.findall(r"\d+", response))  # ['42', '7']
```

`42` 是一串连续数字。`findall()` 在这里返回全文中的所有数字串。若用 `r"(\d+)-(\d+)"` 匹配 `123-456`，`group(1)` 得到 `"123"`，`group(2)` 得到 `"456"`。

---

## 11. 文件读写：with / JSON

训练工程中经常需要读取配置文件、保存数据和记录实验结果。

### 11.1 JSON 文件读取

假设有一个 `config.json`：

```json
{
    "learning_rate": 0.0001,
    "batch_size": 32,
    "epochs": 10
}
```

Python 读取：

```python
import json

with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

print(config["learning_rate"])
```

### 11.2 JSON 文件写入

```python
import json

config = {
    "learning_rate": 1e-4,
    "batch_size": 32
}

with open("config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)
```

### 11.3 with 的作用

```python
with open("data.json", "r") as f:
    data = json.load(f)
```

`with` 可以自动管理文件资源，在代码块结束后自动关闭文件。

### json.dump() 如何把数据写入文件？

- **要点**
  - `json.dump(data, f, ...)` 把 Python 数据转换成 JSON 并写入文件对象 `f`。`data` 可以是字典或列表等可序列化对象。
  - `ensure_ascii=False` 保留中文等非 ASCII 字符。默认的 `True` 会把“答案”写成 `\u7b54\u6848` 这样的转义形式。`indent=4` 让 JSON 每层缩进四个空格。
  - `"w"` 会创建文件或清空已有文件，`encoding="utf-8"` 设置文件编码。退出 `with` 代码块时文件会自动关闭。
- **例子**

```python
import json

data = {"答案": 42}

with open("result.json", "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=4)
```

```json
{
    "答案": 42
}
```

---

## 12. 异常处理：try / except / raise

异常处理用于避免程序因为某些错误直接中断。

### 12.1 try / except

```python
try:
    result = 10 / 0

except ZeroDivisionError:
    print("Cannot divide by zero")
```

### 12.2 捕获 ValueError

```python
try:
    reward = float("abc")

except ValueError:
    print("Invalid reward")
```

### 12.3 raise 主动抛出异常

```python
def calculate_average(rewards):

    if len(rewards) == 0:
        raise ValueError("Rewards cannot be empty")

    return sum(rewards) / len(rewards)
```

在训练工程中，异常处理可以用于检查数据格式、配置参数和训练输入是否合法。

### except Exception as error 捕获什么？为什么能打印错误？

- **要点**
  - `Exception` 和 `ValueError` 是 Python 内置的异常类，可以直接用。`ValueError` 是 `Exception` 的子类，例如 `int("abc")` 接收到了字符串，但字符串的内容无法转换为整数。
  - 执行 `try` 时抛出异常，Python 会执行第一个匹配的 `except` 分支。`as error` 将这次实际抛出的异常对象绑定到变量 `error`。`print(error)` 显示该对象的字符串表示。捕获发生在代码运行时，即使没有日志文件也能捕获。
  - `except Exception` 还能捕获 `1 + "2"` 触发的 `TypeError`、`10 / 0` 触发的 `ZeroDivisionError`、`[10, 20][5]` 触发的 `IndexError` 和 `{"name": "小明"}["age"]` 触发的 `KeyError`。Ctrl+C 触发的 `KeyboardInterrupt` 不属于 `Exception`。把 `2 + 3` 写成 `2 * 3` 会正常算出 `6`，因此也不会进入 `except`。
- **例子**

```python
try:
    int("abc")
except Exception as error:
    print(type(error).__name__)  # ValueError
    print(error)                # invalid literal for int() with base 10: 'abc'
```

如果只处理输入无法转换成整数的情况，可以用 `except ValueError as error:`。若两个分支都写，把 `ValueError` 分支放在更宽泛的 `Exception` 分支前面。

---

## 13. 面向对象编程：class / self

面向对象编程是理解 verl、slime 等训练框架代码的重要基础。

### 13.1 定义类

```python
class RLTrainer:

    def __init__(self, samples):
        self.samples = samples
        self.global_step = 0

    def train_step(self):
        print("Training...")
```

### 13.2 创建对象

```python
samples = []

trainer = RLTrainer(samples)
```

创建对象时，Python 会自动调用 `__init__()`。

### 13.3 理解 self

`self` 表示当前对象本身。

```python
self.samples = samples
self.global_step = 0
```

表示把训练数据和训练步数保存为当前对象的属性。

### 13.4 调用方法

```python
trainer.train_step()
```

### 13.5 继承

```python
class BaseTrainer:

    def train(self):
        print("Base training")


class GRPOTrainer(BaseTrainer):

    def train(self):
        print("GRPO training")
```

```python
trainer = GRPOTrainer()
trainer.train()
```

输出：

```text
GRPO training
```

这里 `GRPOTrainer` 继承了 `BaseTrainer`，并重写了 `train()` 方法。

阅读大型训练框架时，经常需要理解父类、子类和方法重写。

---

## 14. Lambda（匿名函数）

Lambda 用于定义简单的匿名函数。

```python
square = lambda x: x * x

print(square(5))  # 25
```

等价于：

```python
def square(x):
    return x * x
```

也可以与排序一起使用：

```python
samples = [
    {"name": "A", "reward": 0.7},
    {"name": "B", "reward": 0.9},
    {"name": "C", "reward": 0.5}
]

samples.sort(key=lambda x: x["reward"])

print(samples)
```

这里按照 Reward 从小到大排序。

---

## 15. 装饰器（Decorator）

装饰器用于在不直接修改原函数代码的情况下，为函数增加额外功能。

```python
def logger(func):

    def wrapper():
        print("Function starts")

        func()

        print("Function ends")

    return wrapper
```

使用装饰器：

```python
@logger
def train():
    print("Training...")
```

调用：

```python
train()
```

输出：

```text
Function starts
Training...
Function ends
```

`@logger` 等价于：

```python
train = logger(train)
```

在训练框架中，经常可以看到 `@xxx` 形式的装饰器。理解其作用，有助于阅读框架中的函数包装、日志和执行控制逻辑。

---

## 16. Generator（生成器）和 yield

生成器可以逐个产生数据，而不是一次性把所有数据都放在内存中。

### 16.1 普通函数

```python
def get_numbers():
    return [1, 2, 3]
```

调用时直接返回完整列表。

### 16.2 生成器函数

```python
def get_numbers():

    yield 1
    yield 2
    yield 3
```

调用：

```python
numbers = get_numbers()

for number in numbers:
    print(number)
```

输出：

```text
1
2
3
```

`yield` 会产生一个值，并暂停函数执行；下一次迭代时继续执行。

生成器适合处理大量数据，例如数据集迭代、流式数据读取等。

### yield i 怎样暂停和继续执行？

- **要点**
  - 调用 `generate_numbers()` 会创建生成器对象，第一次调用 `next(g)` 时才开始执行函数体。
  - `yield i` 交出当前的 `i` 并暂停函数。下一次 `next(g)` 从暂停处恢复执行，直到得到下一个值或函数结束。
  - 如果把下面的 `yield i` 改成 `return i`，函数会在第一轮循环直接返回 `0` 并结束。
- **例子**

```python
def generate_numbers():
    for i in range(3):
        yield i

g = generate_numbers()
print(next(g))  # 0
print(next(g))  # 1
print(next(g))  # 2
```

再调一次 `next(g)` 会抛出 `StopIteration`。用 `for` 遍历生成器时，循环会在取完后自动结束。

---

# 17. 三道综合练习题及参考答案

## 题目 1：使用 zip 遍历，计算 Reward 和平均 Reward

要求：

1. 给定模型生成的回答 `responses` 和标准答案 `answers`。
2. 逐个计算 Reward。
3. 计算平均 Reward。

参考答案：

```python
responses = [
    "The answer is 4",
    "The answer is 5",
    "The answer is 6",
    "The answer is 4"
]

answers = ["4", "5", "6", "4"]


def calculate_reward(response, answer):

    if answer in response:
        return 1.0
    else:
        return 0.0


rewards = []

for response, answer in zip(responses, answers):

    reward = calculate_reward(response, answer)

    rewards.append(reward)


average_reward = sum(rewards) / len(rewards)

print("Rewards:", rewards)
print("Average Reward:", average_reward)
```

输出：

```text
Rewards: [1.0, 1.0, 1.0, 1.0]
Average Reward: 1.0
```

涉及知识点：

- List
- 函数
- for 循环
- zip()
- append()
- sum()
- len()

## 题目 2：使用 List Comprehension 筛选 Reward

要求：给定一组 Reward，筛选出所有 Reward 大于等于 0.8 的数据。

参考答案：

```python
rewards = [0.3, 0.9, 0.7, 1.0, 0.5, 0.85, 0.2]

high_rewards = [
    reward
    for reward in rewards
    if reward >= 0.8
]

print(high_rewards)
```

输出：

```text
[0.9, 1.0, 0.85]
```

也可以对 List[Dict] 进行筛选：

```python
samples = [
    {"response": "A", "reward": 0.9},
    {"response": "B", "reward": 0.3},
    {"response": "C", "reward": 1.0},
    {"response": "D", "reward": 0.5}
]

high_reward_samples = [
    sample
    for sample in samples
    if sample["reward"] >= 0.8
]

print(high_reward_samples)
```

涉及知识点：

- List Comprehension
- Dict
- for 循环
- if 条件判断

## 题目 3：实现一个简单的 RLTrainer 类

要求：

1. 初始化训练数据。
2. 初始化 `global_step = 0`。
3. 实现 `train_step()` 方法。
4. 每次调用 `train_step()`，计算所有样本的平均 Reward。
5. 每次训练完成后，`global_step` 加 1。

参考答案：

```python
class RLTrainer:

    def __init__(self, samples):

        self.samples = samples
        self.global_step = 0

    def train_step(self):

        rewards = []

        for sample in self.samples:

            reward = sample["reward"]

            rewards.append(reward)

        average_reward = sum(rewards) / len(rewards)

        self.global_step += 1

        return average_reward


# 准备训练数据
samples = [
    {"response": "A", "reward": 0.9},
    {"response": "B", "reward": 0.7},
    {"response": "C", "reward": 1.0},
    {"response": "D", "reward": 0.8}
]


# 创建 Trainer 对象
trainer = RLTrainer(samples)


# 执行三次训练
for i in range(3):

    average_reward = trainer.train_step()

    print(
        f"Step: {trainer.global_step}, "
        f"Average Reward: {average_reward:.2f}"
    )
```

输出：

```text
Step: 1, Average Reward: 0.85
Step: 2, Average Reward: 0.85
Step: 3, Average Reward: 0.85
```

更接近工程代码的版本：

```python
class RLTrainer:

    def __init__(self, samples):

        self.samples = samples
        self.global_step = 0

    def compute_rewards(self):

        rewards = [
            sample["reward"]
            for sample in self.samples
        ]

        return rewards

    def train_step(self):

        rewards = self.compute_rewards()

        average_reward = sum(rewards) / len(rewards)

        self.global_step += 1

        metrics = {
            "global_step": self.global_step,
            "average_reward": average_reward
        }

        return metrics
```

调用：

```python
trainer = RLTrainer(samples)
metrics = trainer.train_step()

print(metrics["global_step"])
print(metrics["average_reward"])
```

这个版本把 Reward 计算和训练步骤拆分成两个方法，代码职责更加清晰。

注意：这只是训练器结构的简化模拟，还没有真正执行模型前向、Loss 计算、反向传播和参数更新。

---

# 18. Python 基础语法掌握清单

| 知识点 | 重要程度 | 目标 |
|---|---|---|
| List | 必须掌握 | 熟练创建、访问、修改和遍历 |
| Dict | 必须掌握 | 熟练处理 Key-Value 数据 |
| List + Dict | 必须掌握 | 能处理 List[Dict] 训练数据 |
| Tuple / Set | 需要掌握 | 理解基本用法 |
| if / else | 必须掌握 | 能编写条件判断 |
| for / while | 必须掌握 | 能编写循环 |
| enumerate / zip | 必须掌握 | 能遍历复杂数据 |
| 函数 | 必须掌握 | 能定义、调用和拆分函数 |
| *args / **kwargs | 需要掌握 | 能理解参数传递和解包 |
| List Comprehension | 必须掌握 | 能简洁地过滤和转换数据 |
| 字符串处理 | 需要掌握 | 能处理 Prompt 和 Response |
| JSON / 文件读写 | 需要掌握 | 能读取配置和数据 |
| try / except | 需要掌握 | 能处理常见异常 |
| class / self | 必须掌握 | 能读懂训练器和 Worker |
| Lambda | 了解即可 | 能读懂常见匿名函数 |
| 装饰器 | 需要掌握 | 能理解 `@xxx` 的作用 |
| Generator / yield | 需要掌握 | 能理解数据迭代和流式处理 |
| 模块与包 | 需要掌握 | 能理解 import 和项目结构 |

---

# 19. 下一阶段学习方向

完成 Python 基础语法后，建议进入 PyTorch。

学习顺序：

1. Tensor：理解张量创建、维度、Shape、索引和运算。
2. Autograd：理解计算图、梯度和 `backward()`。
3. nn.Module：理解模型定义、参数和前向传播。
4. Loss：理解损失函数及其计算。
5. Optimizer：理解 SGD、AdamW 和参数更新。
6. Training Loop：理解完整训练循环。
7. GPU：理解 `.to("cuda")`、设备管理和混合精度。
8. Distributed Training：初步理解 DDP、FSDP 和多卡训练。

最终目标：能够把 Python 基础语法与 PyTorch 结合起来，独立写出一个简化的 GRPO 训练流程，并逐步读懂 verl 和 slime 的核心代码。

---

### 高频面试追问（大模型后训练｜算法工程手撕向）
1. **`[延伸追问]` 在写 RL Verifier 或大数据清洗脚本时，为什么常用生成器（`yield`）流式读 JSONL？**
   - **答题抓手**：训练集动辄几十万条甚至上百 GB，一次性 `json.load` 读进列表会撑爆内存；用 `with open(...)` 逐行 `yield json.loads(line)` 实现 $O(1)$ 内存流式处理，配合 `multiprocessing` 做 CPU 规则过滤（如空壳探针十几秒扫完 9.5 万条）。
2. **`[面经高频]` 手写正则抽取模型回答里的答案（如 `\boxed{...}` 或 `#### 42`）时，怎么处理多次匹配与异常格式？**
   - **答题抓手**：优先先剥离 `<think>...</think>`，用 `re.findall` 取**最后一个匹配**（避免把思考过程里的中间数字当最终答案），并用 `try/except (ValueError, TypeError)` 捕获非法数值转换，保证单个坏样本不打崩整个 RL 训练循环。
