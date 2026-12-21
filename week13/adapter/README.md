---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# 英文单色选槽 · Single-color grounding

[第 13 周实验](../README.md) · 第 1 个检查点，共 3 个 · [配置](adapter_config.json) · [LoRA 权重](adapter_model.safetensors) · [数据字典](../../docs/data.md#w13)

Select one of four sockets from an overhead image and an English color request. This is the first SCARA-trained checkpoint and the initialization for the distractor experiment.

**要检验的问题**　如果背景、零件和槽位都一样，只换一句话中的颜色，输出会跟着改变吗？本阶段从冻结的 SmolVLM 开始，只用两种单色问法。用它重现零样本、线性探针、LoRA 与输入消融之间的差异，或作为[英文双颜色微调](../contrast/README.md)的起点。[训练脚本](../../vla_language.py)在下一阶段把已学增量设为可训练。

## 在同一张图上试一次

按[环境指南](../../docs/setup.md)准备 CUDA、BF16 推理依赖和 SO-101 网格。从仓库根目录运行。默认在 `.venv/smolvlm` 查找基座，缺失时下载。已有本地快照可设置 `SMOLVLM_PATH`。

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter adapter --frame 152 --instruction "Place the part in the blue socket."
```

[帧 152](../labels.csv)属于 SO-101，A、B、C、D 依次是红、黄、蓝、绿。请求蓝色，参考答案 **C**。再请求绿色时正确答案变成 D。保持帧号，单独改变颜色能检查模型是否利用了文字。 终端里的 `Selected fixture only` 只检查模型所选槽内的物理状态，指令是否满足还要对照参考字母。

## 权重怎样接入

1. 准备 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。推理调用 [vla_model.load](../../vla_model.py) 并传 `adapter="adapter"`，将本目录的 PEFT 增量加载到 `net.model.text_model`。一次只挂这一个目录。前序适配器用于训练初始化。
2. 顶视相机提供 320 × 320 RGB。预处理关闭图像切片，缩放到 512 × 512，提供 64 个视觉 token。附加位置问题后，在最后一个有效文本位置读取四个带前导空格的答案词分数。取最大值对应的槽位。
3. 按相机画面从上到下逐行编号，左上 A = 0、右上 B = 1、左下 C = 2、右下 D = 3。控制器另用几何标定、逆解和伺服完成运动。权重本身没有关节指令、避障或重试输出。

## 数据划分与训练选择

24 种排列中，训练用 16 种，验证和测试各留 4 种。只用 SCARA 的 96 幅训练图更新参数，用 8 幅验证图的交叉熵选择轮次。测试对每台机械臂使用 48 幅图。同图多问会重复使用视觉特征，相同动作还会复用物理轨迹。

每幅训练图分配四个目标，每个目标各问两次，分别使用 socket 和 fixture。96 × 4 × 2 得到 768 条监督，8 幅验证图按同样方式得到 64 条。没有用 SO-101 的动作结果反向更新参数。训练循环用时 67.22 s，峰值显存 2,502.84 MiB。

| 设置 | 本次训练记录 |
| --- | --- |
| 训练 / 验证图文对 | 768 / 64 |
| 随机种子 | 1317 |
| 选中轮次 / 总轮次 | 6 / 12，以验证交叉熵最低为准 |
| 选中轮次验证表现 | 交叉熵 0.00038681，选对 64 / 64 |
| 训练范围 | 文本解码器 30 层的 Q、V 投影增量，共 460,800 个参数 |
| LoRA 设置 | 秩 8，alpha 16，dropout 0.05，不训练偏置 |
| 优化器 | AdamW，批量 24，余弦退火，学习率 0.00045 → 0.00003 |
| 设备与精度 | RTX 3060，冻结 BF16 基座 |
| 复核文件 | [每轮训练和验证](../training.csv) · [硬件、耗时和选择结果](../runtime.json) |

第 6 轮和第 12 轮均为全对，但第 12 轮的验证交叉熵已升至约 0.000773。最后一次更新与发布的检查点不同。

## 从 576 条请求读出三种不同的结果

每个平台的 48 张图各有 3 种问法和 4 个目标。`correct` 表示位置答对，`seated` 表示在选中槽落座，`success` 要求两者同时成立。末列还要求同一帧、同一问法下四个目标都选对。

| 平台 | 位置答对 | 在要求的槽内落稳 | 同图四问全对 |
| --- | ---: | ---: | ---: |
| SCARA | 552/576 | 540/576 | 120/144 |
| SO-101 | 532/576 | 532/576 | 105/144 |

SCARA 上有 12 次选对目标但放置未达标，SO-101 上这个差额为零。灰图和去色指令两项消融在每个平台各答对 144/576。每组四问目标均衡，固定选同一个位置也会命中四分之一。冻结特征的线性探针分别完成 305 和 256 次正确落座。完整分组见[得分表](../scores.csv)，[物理分支](../physics.csv)需要从预测行取 `robot, scene, action` 联表，不能直接拿 `frame` 当场景号。

### 复算一行结果

在仓库根目录运行。输出两行，依次是平台、请求数、选对数、任务成功数和四问全对组数。

```python
import csv
from collections import defaultdict
with open("week13/predictions.csv", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["method"] == "lora"]
for arm in ("scara", "so101"):
    selected = [r for r in rows if r["robot"] == arm]
    groups = defaultdict(list)
    for r in selected:
        groups[r["frame"], r["template"]].append(int(r["correct"]))
    print(arm, len(selected), sum(map(sum, groups.values())),
          sum(int(r["success"]) for r in selected), sum(sum(v) == 4 for v in groups.values()))
```

[逐条预测](../predictions.csv)还保留每条指令和置信度。该分数来自四个备选项内部的竞争，不能直接当成机械完成概率。

## 重训和使用边界

先按[完整流程](../README.md)准备标签、图像与基座。`.venv/bin/python vla_train.py` 会重写当前目录权重及训练日志。`.venv/bin/python vla_eval.py` 重新评测。要保留已发布结果，请先在独立副本中操作。上表为仓库快照，训练用时和显存仅代表记录所用设备。

固定相机和四种已知颜色是本实验的前提。缺色、同色多槽、无法满足的任务都没有专用拒答类，模型仍会返回一个位置。仅在仿真工位上验证。单独分发前请核对基座条款并保留配置和版本信息。
<!-- /scara-card -->
