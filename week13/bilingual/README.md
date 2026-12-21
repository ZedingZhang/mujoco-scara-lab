---
base_model: HuggingFaceTB/SmolVLM-256M-Instruct
library_name: peft
tags:
- lora
- robotics
---

<!-- scara-card -->
# 中英文选槽及否定句诊断 · Bilingual socket selection

[第 13 周实验](../README.md) · 第 3 个检查点，共 3 个 · [配置](adapter_config.json) · [LoRA 权重](adapter_model.safetensors) · [数据字典](../../docs/data.md#w13)

Continue from the English distractor checkpoint. Performance depends strongly on the Chinese template. The continuous control experiments reuse this adapter as a frozen feature extractor.

**要检验的问题**　增加少量中文模板后，换一种说法还能选中同一个槽吗？本阶段从[英文双颜色权重](../contrast/README.md)继续训练。[第 14 周](../../week14/README.md)和[第 15 周](../../week15/README.md)固定本权重，另训连续动作头。这里的正确数仅评价四个候选位置。

## 在同一张图上试一次

按[环境指南](../../docs/setup.md)准备 CUDA、BF16 推理依赖和 SO-101 网格。从仓库根目录运行。默认在 `.venv/smolvlm` 查找基座，缺失时下载。已有本地快照可设置 `SMOLVLM_PATH`。

```bash
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
```

[帧 152](../labels.csv)属于 SO-101，A、B、C、D 依次是红、黄、蓝、绿。请求绿色，参考答案 **D**。保持画面，把指令改成“我要绿色那个，不是蓝色的。”，[逐条记录](../bilingual.csv)中的动作变成 2，也就是蓝色 C。改成“跳过蓝色槽，把工件放入绿色槽。”又选回 D。 终端里的 `Selected fixture only` 只检查模型所选槽内的物理状态，指令是否满足还要对照参考字母。

## 权重怎样接入

1. 准备 [SmolVLM-256M-Instruct 固定版本](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。推理调用 [vla_model.load](../../vla_model.py) 并传 `adapter="bilingual"`，将本目录的 PEFT 增量加载到 `net.model.text_model`。一次只挂这一个目录。前序适配器用于训练初始化。
2. 顶视相机提供 320 × 320 RGB。预处理关闭图像切片，缩放到 512 × 512，提供 64 个视觉 token。附加位置问题后，在最后一个有效文本位置读取四个带前导空格的答案词分数。取最大值对应的槽位。
3. 按相机画面从上到下逐行编号，左上 A = 0、右上 B = 1、左下 C = 2、右下 D = 3。控制器另用几何标定、逆解和伺服完成运动。权重本身没有关节指令、避障或重试输出。

## 数据划分与训练选择

24 种排列中，训练用 16 种，验证和测试各留 4 种。只用 SCARA 的 96 幅训练图更新参数，用 8 幅验证图的交叉熵选择轮次。测试对每台机械臂使用 48 幅图。同图多问会重复使用视觉特征，相同动作还会复用[物理轨迹](../physics.csv)。

[样本表](../bilingual_labels.csv)为每个目标保留三种英文模板，增加两种中文单色措辞和“不要某色，请选目标色”。中文训练中的双颜色句把目标放在最后。测试特意加入把目标放在前面的 `zh_first` 和不同措辞的 `zh_last`，同时考查新单色说法 `zh_novel`。每幅训练图有 4 × 6 条监督。训练循环用时 104.85 s，峰值显存 2,911.70 MiB。

| 设置 | 本次训练记录 |
| --- | --- |
| 训练 / 验证图文对 | 2,304 / 192 |
| 随机种子 | 1319 |
| 选中轮次 / 总轮次 | 5 / 5，以验证交叉熵最低为准 |
| 选中轮次验证表现 | 交叉熵 0.01276315，选对 191 / 192 |
| 训练范围 | 文本解码器 30 层的 Q、V 投影增量，共 460,800 个参数 |
| LoRA 设置 | 秩 8，alpha 16，dropout 0.05，不训练偏置 |
| 优化器 | AdamW，批量 24，余弦退火，学习率 0.00018 → 0.00002 |
| 设备与精度 | RTX 3060，冻结 BF16 基座 |
| 复核文件 | [每轮训练和验证](../bilingual_training.csv) · [硬件、耗时和选择结果](../bilingual_runtime.json) |

验证集准确率从第 1 轮约 84.90% 升至第 5 轮约 99.48%。这些样本按训练结构生成。新说法和中文前置目标语序的表现需另读测试表。

## 用同一批次看中文迁移

每个模板族在每台机械臂上有 **192 条请求**。表中都是位置答对数，斜线分隔前置和后置两种模板的独立计数。两台机械臂共享颜色排列和场景扰动。

| 模板族与 `kind` 取值 | SCARA | SO-101 |
| --- | ---: | ---: |
| 英文单色 `single` | 189 | 185 |
| 英文目标在前 / 在后 `first / last` | 186 / 188 | 181 / 179 |
| 中文单色 `chinese` | 179 | 155 |
| 新中文单色措辞 `zh_novel` | 171 | 167 |
| 中文目标在前 / 在后 `zh_first / zh_last` | 97 / 155 | 85 / 143 |

在[配对汇总](../bilingual_scores.csv)中，SO-101 新中文单色说法从 48/192 提高到 167/192。中文目标在前时只答对 85 条，余下的 107 条里既有指向被排除颜色的，也有选中句中未提及颜色的。不能用单色成绩推断会处理一般否定句。

### 从同一帧核对四种中文请求

以下查询只需要标准库。输出含模板名、文字、目标、实际动作和最终成功位。对比 `chinese`、`zh_novel` 与另两行可以固定图像、目标与平台，观察哪句改变了动作。

```python
import csv
with open("week13/bilingual.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if (r["model"], r["frame"], r["target"]) != ("bilingual", "152", "3"):
            continue
        if r["kind"] == "chinese" or r["kind"].startswith("zh_"):
            print(r["kind"], r["instruction"], r["target"], r["action"], r["success"])
```

如需用早一阶段作对照，在同一文件中把模型名改为 `contrast`。两次评测的批次构成有变化，个别预测可能不同，避免从两张不同汇总表直接拼出增益。

## 重训和使用边界

先按[完整流程](../README.md)准备标签、图像与英文双颜色权重。`.venv/bin/python vla_language.py --bilingual` 会重写当前目录权重及训练日志，并生成本阶段比较表。要保留已发布结果，请先在独立副本中操作。上表为仓库快照，训练用时和显存仅代表记录所用设备。

固定相机和四种已知颜色是本实验的前提。缺色、同色多槽、无法满足的任务都没有专用拒答类，模型仍会返回一个位置。仅在仿真工位上验证。单独分发前请核对基座条款并保留配置和版本信息。
<!-- /scara-card -->
