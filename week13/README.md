[实验索引](../README.md#week13) · [数据字典](../docs/data.md#w13) · [判分](../docs/metrics.md) · [运行环境](../docs/setup.md)

# 第 13 周 · 用同一张工位图检验颜色、指令和选槽

**一句话换一个目标，画面保持不变。** 这让我们能检查模型到底使用了哪些输入。第一阶段微调只看过 96 张 SCARA 训练图。迁移到 SO-101 后，576 条英文单色请求中选对 532 条。按同图同模板的四种颜色一起判分，144 组中只有 105 组全对。后续两次微调专门考察含干扰色的英文和中文表达。

[![SO-101 的同一张图，四条指令分别把工件放入红、绿、蓝、黄四个槽](../week13/actions.png)](../week13/actions.mp4)

[同图四条指令的物理回放](actions.mp4) · [英文单色模型卡](adapter/README.md) · [英文双颜色模型卡](contrast/README.md) · [双语模型卡](bilingual/README.md)

## 模型只需回答一个字母

相机在取料前生成 320 × 320 RGB。每幅图有红、绿、蓝、黄各一个槽，位置按相机行优先顺序编号。所有槽都有碰撞网格。下表的坐标相对于标称放料点，动作的偏航均为零。

| 候选 | 数组索引 | 图像方位 | 相对标称放料点 XY（mm） |
| --- | ---: | --- | --- |
| A | 0 | 左上 | −29，+67 |
| B | 1 | 右上 | +44，+67 |
| C | 2 | 左下 | −29，−17 |
| D | 3 | 右下 | +44，−17 |

[推理实现](../vla_model.py)使用 [SmolVLM-256M-Instruct 固定修订](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)。关闭图像切片，处理到 512 × 512。冻结视觉主干与连接层，每幅图可缓存 64 个视觉 token。文本端加入四个位置选项，在最后一个有效 token 的隐藏向量上取带前导空格的四个答案词的投影分数。训练使用四分类交叉熵，执行取最高分。

模型接收图像和任务句，不读平台编号、仿真颜色列表或槽位真值。确定 A–D 后，标定表、逆解和伺服完成运动。这里没有拒绝指令的输出。如果图里少一种颜色、多个槽同色或句意有歧义，仍会选一个字母。第 14 周另行处理槽中心偏离标称值的问题。

## 怎样排除靠位置猜颜色

把 24 种颜色排列按循环换色分组。不同划分不共享排列，划分内部各色位置平衡。测试每台各 48 张图，其中常规 24 张每轴平移 ±1 mm，压力组 24 张将范围扩大到 ±3.5 mm，另加成像平移、旋转、模糊和噪声。每条模板都要在同一图上请求四种目标。只在 SCARA 拟合和选轮。

| 划分 | 图像数 | 指令与动作对 | 变化 |
| --- | ---: | ---: | --- |
| 训练 | 96 | 768 | 16 种排列，每张图四个目标、两种英文句式 |
| 验证 | 8 | 64 | 留出四种排列，按最低验证损失选权重 |
| 测试 · SCARA | 48 | 576 | 四种新排列，每张图四个目标，一种已见和两种新句式 |
| 测试 · SO-101 | 48 | 576 | 匹配同一批配色、工位偏差与光学扰动，更换机械臂 |

零样本、线性探针和 LoRA 共用四个候选。探针使用冻结的 576 维特征和训练集归一化统计。LoRA 训练 30 层文本解码器的 Q、V 投影增量，秩 8、alpha 16、dropout 0.05，共 460,800 个参数。基座 BF16，优化器 AdamW，批大小 24，采用余弦退火。按验证交叉熵选检查点。

![零样本、线性探针、LoRA 与图像及语言消融的对照](../week13/grounding.png)

| 第一阶段方法 | SCARA 选对 | SO-101 选对 | SCARA 指定槽落座 | SO-101 指定槽落座 |
| --- | ---: | ---: | ---: | ---: |
| 零样本，限制同一动作词表 | 24.7% | 24.5% | 24.0% | 24.5% |
| 冻结多模态特征，训练线性探针 | 54.0% | 44.4% | 53.0% | 44.4% |
| LoRA | **95.8%** | **92.4%** | **93.8%** | **92.4%** |
| LoRA，图像替换为纯灰 | 25.0% | 25.0% | 24.3% | 25.0% |
| LoRA，改用不含颜色的统一指令 | 25.0% | 25.0% | 24.5% | 25.0% |

替换成纯灰图或去掉目标颜色后，单条命中率均回落至 25%。结合固定画面改变目标的设计，说明当前任务需要同时利用图像与文本。尚未测试开放类别、复杂指代或未标定相机。

### 从模型预测到指定槽落座

[physics.csv](physics.csv)对两台各 48 张图分别执行四个候选，共 384 条真实物理分支。每张图复用抓取快照。联表时从预测行取 `robot, scene, action`，例如 SO-101 的 `frame=152` 对应 `scene=104`，物理表没有 `frame` 列。SCARA 的 192 次中有 188 次落稳，SO-101 为 192 次。语言变化只影响选中了哪个分支，因此不同句式可以复用同一动作的物理结果。

- `correct` 比较 `action` 与 `target`，即是否理解了请求。
- `seated` 查对应平台、场景和模型实际动作的落座结果。即使选错，工件也可能在其他槽里放得很稳。
- `success` 同时要求选对和落座。SCARA 的 552 条正确选择中有 540 条在指定槽落稳。SO-101 第一阶段的全部端到端失败来自错槽。
- `all_four` 按同一帧、同一模板聚合，仅当四种颜色请求都选对才加一。该指标只测选槽，不再乘以物理结果。

## 干扰色和中文扩展

第二阶段继续训练首阶段选定的参数，增加目标在前、目标在后两种英语双颜色模板，同时保留单色句。第三阶段继续训练第二阶段的参数，在三种英文表达之外加入两种中文单色模板和一种先否定后指定颜色的中文模板。推理只加载所需阶段的一份适配器。

| 阶段与适配器 | 训练对数 | 轮次 / 选中 | 训练耗时 | 记录 |
| --- | ---: | ---: | ---: | --- |
| [英文单色](../week13/adapter) | 768 | 12 / 6 | 67.2 s | [训练曲线](../week13/training.csv) · [环境](../week13/runtime.json) |
| [英文干扰色](../week13/contrast) | 1,152 | 5 / 5 | 46.8 s | [训练曲线](../week13/contrast_training.csv) · [环境](../week13/contrast_runtime.json) |
| [中英混合](../week13/bilingual) | 2,304 | 5 / 5 | 104.9 s | [训练曲线](../week13/bilingual_training.csv) · [环境](../week13/bilingual_runtime.json) |

在[英文扩展测试](language_scores.csv)中，SO-101 的两组干扰色合计由 308/384 增至 334/384，中文单色仅 50/192。后续[双语对照](bilingual_scores.csv)使用相同的留出画面，新增中文模板。下表的英文阶段指 `contrast`，双语阶段指 `bilingual`。

![中英文混合训练前后的选槽准确率，含中文新句式与两种目标词序](../week13/language.png)

| 句式 · 每平台各 192 条 | SCARA 英文阶段 | SCARA 双语阶段 | SO-101 英文阶段 | SO-101 双语阶段 |
| --- | ---: | ---: | ---: | ---: |
| 英文单色 | 97.9% | 98.4% | 96.4% | 96.4% |
| 英文目标在前 | 93.2% | 96.9% | 83.3% | 94.3% |
| 英文目标在后 | 98.4% | 97.9% | 89.6% | 93.2% |
| 中文单色 | 28.1% | 93.2% | 25.5% | 80.7% |
| 中文单色新说法 | 26.6% | 89.1% | 25.0% | 87.0% |
| 中文目标在前 | 28.6% | 50.5% | 24.5% | 44.3% |
| 中文目标在后 | 27.6% | 80.7% | 27.6% | 74.5% |

SO-101 新中文单色句式从 48/192 增至 167/192，英文单色保持 185/192。双语模型在中文目标在前时只有 85/192，在后时为 143/192。措辞与顺序同时改变，不能把差距只归给词序。两次评测中同一 `contrast` 权重的中文单色命中分别为 50 与 49。批次组成和补齐长度不同，现有证据不足以锁定原因。比较模型时在同一张表内配对。

### 查一句误解的指令

第 152 帧从 A 到 D 依次是红、黄、蓝、绿。直接要求绿色时，目标为 D。若说「我要绿色那个，不是蓝色的。」，记录里却选了 C。该模板在 SO-101 上有 107 次错误，51 次选了被排除色，56 次选了句子里没有提到的颜色。

```python
import csv
with open("week13/bilingual.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["model"] == "bilingual" and r["frame"] == "152" and r["target"] == "3":
            print(r["kind"], r["instruction"], "ABCD"[int(r["action"])], r["correct"])
```

## 运行顺序和文件变化

需要 CUDA、[VLA 依赖](../requirements-vla.txt)及 SO-101 资源。基座默认放在 `.venv/smolvlm`，也可设置 `SMOLVLM_PATH`。单例依次核对输出字母 C、D，再看 `Selected fixture only` 中的落座结果。

```bash
.venv/bin/python -m pip install -r requirements-vla.txt
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --frame 152 --instruction "Place the part in the blue socket."
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
.venv/bin/python -m unittest -v test_vla
```

以下按依赖顺序重建数据、权重和报告。`vla_eval.py` 不给帧号时会重算首阶段批量表。两个语言扩展入口都包含训练，会改写对应权重与记录。训练时间不含下载、全量视觉特征提取或物理仿真。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python vla_cell.py
.venv/bin/python vla_physics.py --jobs 8
.venv/bin/python vla_train.py
.venv/bin/python vla_eval.py
.venv/bin/python vla_language.py
.venv/bin/python vla_language.py --bilingual
.venv/bin/python plot_vla.py
.venv/bin/python vla_video.py
.venv/bin/python -m unittest -v test_vla
```

| 想复核的步骤 | 实现 | 产物 |
| --- | --- | --- |
| 生成工位和分支 | [vla_cell](../vla_cell.py)、[vla_physics](../vla_physics.py) | [图像](images.npz)、[指令与真值](labels.csv)、[物理执行](physics.csv) |
| 首阶段拟合与评测 | [vla_train](../vla_train.py)、[vla_eval](../vla_eval.py) | [探针](probe.npz)、[逐条预测](predictions.csv)、[分组统计](scores.csv) |
| 两次扩展 | [vla_language](../vla_language.py) | [英文逐条](language.csv)、[双语逐条](bilingual.csv) |
| 核验与展示 | [测试](../test_vla.py)、[绘图](../plot_vla.py)、[视频](../vla_video.py) | [首阶段结果图](grounding.png)、[语言结果图](language.png) |

---

[← 第 12 周 · 主动感知与 DAgger](../week12/README.md)　·　[第 14 周 · 连续位姿、松爪与编码器反馈 →](../week14/README.md)
