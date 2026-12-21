---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

# 三件工单规划适配器 · SCARA three-job planner

[第 17 周实验](../README.md) · [模型配置](adapter_config.json) · [LoRA 权重](adapter_model.safetensors) · [训练记录](../training.csv) · [加载环境](../../docs/setup.md#cuda)

**用途**　在 SCARA 仿真中，利用当前工单、旧记忆和本次回执更新三项任务的状态，并生成剩余动作序列。模型仅规划何时去哪个颜色的槽、何时等、何时停止。选槽、位姿估计、碰撞检查和关节执行由其他模块负责。

## 加载位置与版本要求

| 项目 | 值 |
| --- | --- |
| 基座 | `HuggingFaceTB/SmolVLM-256M-Instruct`，修订 `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` |
| 作用位置 | `net.model.text_model` 的 `q_proj`、`v_proj`，视觉编码器与语言输出头冻结 |
| 参数 | LoRA 秩 8，alpha 16，dropout 0.05，不训练偏置，460,800 个可训练参数 |
| 图像 | 第 14 周 SCARA 工位 RGB，320 × 320，启动时编码后可缓存 |
| 推理接口 | [vla_model.load](../../vla_model.py) 接收适配器的绝对路径。[Planner.predict](../../mission_model.py) 接收视觉特征及提示词列表 |

[选槽 LoRA](../../week13/bilingual/README.md)在另一份模型上运行。规划器从原始 SmolVLM 基座开始训练，未合并第 13 周的权重。两个适配器的四字母槽位和状态词表含义不同。

## 输入、输出与持久化

用 [mission.prompt](../../mission.py) 构造指令。`order` 是三个互不相同的颜色，取自 `red green blue yellow`。`policy` 为 `strict` 或 `flex`。记忆长度为 3，按原始顺序占位。初态为 `NNN`。回执是二元组，工单开始和等待后颜色为空，其他情况使用实际执行项的颜色。

```python
import mission as task
order = ("red", "yellow", "blue")
print(task.prompt(order, "flex", "DNN", ("yellow", "busy")))
```

该例中黄色占用。参考输出为 `DBN` 和 `blue yellow end`。第一个词派蓝，其余动作只作为本轮计划。执行端把 `DBN` 与蓝色回执一起带入下一轮，位置对应关系始终保持红、黄、蓝。

解码前 3 步仅允许 N 待办、D 通过、B 暂时占用、F 首次失败、X 再次失败。之后最多 5 步，仅允许颜色词或 `wait/end/stop`。每步取受限词表最高分，遇到终止词停止追加。单词编码采用带前导空格的 token。替换分词器可能破坏单 token 假设。词表限制只能保证输出类型，还需执行器检查重复派工和重试预算。

## 如何检查一条输出

在仓库根目录、已具备 CUDA 和本地基座的环境中运行。第一条检查灵活改派，第二条检查严格等待。两条都会运行底层选槽与真实物理放置。

```bash
.venv/bin/python mission_live.py --frame 352 --order red yellow blue --job 2 --policy flex --fault busy
.venv/bin/python mission_live.py --frame 352 --order red yellow blue --job 2 --policy strict --fault busy
.venv/bin/python -m unittest -v test_mission
```

## 训练与选择

[mission_train.py](../../mission_train.py)按工单排列隔离数据。16 个顺序生成 640 个训练转移，另 4 个顺序生成 160 个验证转移。正常、占用、一次失败和持续失败按单一故障构造，去重后保留不同旧状态及回执。训练图从 `0:320:5` 的 64 张图中随机取样，验证图从 `320:352:2` 的 16 张中循环配对。

种子 1701，批大小 24，AdamW 初始学习率 0.00045，按优化步余弦下降至 0.00003，梯度范数裁剪为 1。只在答案位置计算交叉熵。12 轮中第 12 轮验证损失最低，约 0.00212，教师提供正确前缀时整条答案准确率为 1.0。训练循环累计约 133.81 秒，见[硬件与版本](../runtime.json)。运行 `.venv/bin/python mission_train.py` 会改写权重、配置和训练记录。

## 已知失败与适用范围

- [闭环评测](../events.csv)使用模型自己写回的记忆。主方法 596 次规划中 590 次状态正确、594 次首动作正确。验证集满分不能保证跨轮记忆正确。
- [组合故障复核](../../week19/matched.csv)发现，第一和第三项已通过，第二项补做时失败，模型容易把 `DFD` 错写为 `DDF`。错误会传到下一轮。部署实验应同时保留真实执行日志和模型写回状态。
- 训练标签来自结构化任务规则。未验证任意自然语言拆解、四件以上的工单、重复颜色、持续占位或真实机械臂。图像特征进入网络，但这些任务的调度标签可以从文本推得。
