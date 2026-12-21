---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# 含干扰颜色的英文选槽 · English distractor grounding

[第 13 周实验](../README.md) · 第 2 个检查点，共 3 个 · [配置](adapter_config.json) · [LoRA 权重](adapter_model.safetensors) · [数据字典](../../docs/data.md#w13)

Continue from the single-color adapter. Evaluate whether the policy can pick the requested color when the prompt names one other socket to avoid.

**要检验的问题**　“用绿色，避开蓝色”和“忽略蓝色，放到绿色”应产生同一个动作。由[单色权重](../adapter/README.md)继续训练，保留单色指令，另加入两种肯定与排除关系。下一阶段的[双语权重](../bilingual/README.md)以此为起点。

## 在同一张图上试一次

按[环境指南](../../docs/setup.md)准备 CUDA、BF16 推理依赖和 SO-101 网格。从仓库根目录运行。默认在 `.venv/smolvlm` 查找基座，缺失时下载。已有本地快照可设置 `SMOLVLM_PATH`。

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter contrast --frame 152 --instruction "Ignore the blue slot. Place the part in the green socket."
```

[帧 152](../labels.csv)属于 SO-101，A、B、C、D 依次是红、黄、蓝、绿。句中先提到蓝色，忽略蓝色后要求绿色，参考答案 **D**。如果输出 C，就选择了被排除的目标，即使工件在蓝色槽内站稳也要算错。 终端里的 `Selected fixture only` 只检查模型所选槽内的物理状态，指令是否满足还要对照参考字母。

## 权重怎样接入

1. 准备 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。推理调用 [vla_model.load](../../vla_model.py) 并传 `adapter="contrast"`，将本目录的 PEFT 增量加载到 `net.model.text_model`。一次只挂这一个目录。前序适配器用于训练初始化。
2. 顶视相机提供 320 × 320 RGB。预处理关闭图像切片，缩放到 512 × 512，提供 64 个视觉 token。附加位置问题后，在最后一个有效文本位置读取四个带前导空格的答案词分数。取最大值对应的槽位。
3. 按相机画面从上到下逐行编号，左上 A = 0、右上 B = 1、左下 C = 2、右下 D = 3。控制器另用几何标定、逆解和伺服完成运动。权重本身没有关节指令、避障或重试输出。

## 数据划分与训练选择

24 种排列中，训练用 16 种，验证和测试各留 4 种。只用 SCARA 的 96 幅训练图更新参数，用 8 幅验证图的交叉熵选择轮次。测试对每台机械臂使用 48 幅图。同图多问会重复使用视觉特征，相同动作还会复用物理轨迹。

[样本表](../contrast_labels.csv)保留单色、目标在前和目标在后三种英文结构。对每个目标，从其余三色按重复号轮换选干扰色。前置模板先指定目标再排除干扰项，后置模板先给 Ignore 再给 Use。每幅训练图有 4 × 3 条监督。测试改写成 slot、socket 等句式，并加入未经中文训练的诊断项。训练循环用时 46.83 s，峰值显存 2,708.78 MiB。

| 设置 | 本次训练记录 |
| --- | --- |
| 训练 / 验证图文对 | 1,152 / 96 |
| 随机种子 | 1318 |
| 选中轮次 / 总轮次 | 5 / 5，以验证交叉熵最低为准 |
| 选中轮次验证表现 | 交叉熵 0.00016766，选对 96 / 96 |
| 训练范围 | 文本解码器 30 层的 Q、V 投影增量，共 460,800 个参数 |
| LoRA 设置 | 秩 8，alpha 16，dropout 0.05，不训练偏置 |
| 优化器 | AdamW，批量 24，余弦退火，学习率 0.00018 → 0.00002 |
| 设备与精度 | RTX 3060，冻结 BF16 基座 |
| 复核文件 | [每轮训练和验证](../contrast_training.csv) · [硬件、耗时和选择结果](../contrast_runtime.json) |

第一轮验证已全部答对。第 1 轮的验证损失约为 0.000285，第 5 轮更低，因此用交叉熵区分相同准确率的检查点。

## 从目标位置判断失误模式

下表每格为 **192 条中的正确选槽数**。一次只固定一个模板族，每个平台有 48 幅图，每图问四种目标。中文诊断只包含单色请求。双颜色两列同时换了语序和措辞，不能将差值完全归因于词序。

| 平台 | 单色 `single` | 目标在前 `first` | 目标在后 `last` | 中文诊断 `chinese` |
| --- | ---: | ---: | ---: | ---: |
| SCARA | 188 | 180 | 189 | 56 |
| SO-101 | 184 | 162 | 172 | 50 |

SO-101 两类英文双颜色请求共 384 条，旧权重选对 308 条，继续训练后选对 334 条。单看两列会发现本次后置目标多选对 10 条。中文单色仍接近每四条对一条。这里应在同一份[汇总](../language_scores.csv)内配对。[下一阶段](../bilingual_scores.csv)把本权重与新权重重新组批比较，个别计数相差一两条，请保留批次来源。

### 复算双颜色得分并找出退步样本

用[逐条预测](../language.csv)的帧、目标及模板族对齐两个检查点，排除单色与中文诊断。下例打印总数、两代答对数，再列出一个旧版答对而本版答错的请求，便于对照改写。

```python
import csv
from collections import defaultdict
pairs = defaultdict(dict)
with open("week13/language.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["robot"] == "so101" and r["kind"] in {"first", "last"}:
            pairs[r["frame"], r["target"], r["kind"]][r["model"]] = r
print(len(pairs), *(sum(int(p[m]["correct"]) for p in pairs.values())
                    for m in ("adapter", "contrast")))
for k, p in pairs.items():
    if p["adapter"]["correct"] == "1" and p["contrast"]["correct"] == "0":
        print(k, p["contrast"]["instruction"], p["contrast"]["action"])
        break
```

若希望比较两种说法造成的执行后果，可继续按 `robot, scene, action` 查[物理分支](../physics.csv)，并同时保留 `correct` 和 `success`。

## 重训和使用边界

先按[完整流程](../README.md)准备标签、图像与单色权重。`.venv/bin/python vla_language.py` 会重写当前目录权重及训练日志，并生成本阶段比较表。要保留已发布结果，请先在独立副本中操作。上表为仓库快照，训练用时和显存仅代表记录所用设备。

固定相机和四种已知颜色是本实验的前提。缺色、同色多槽、无法满足的任务都没有专用拒答类，模型仍会返回一个位置。仅在仿真工位上验证。单独分发前请核对基座条款并保留配置和版本信息。
<!-- /scara-card -->
