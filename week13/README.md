[项目首页](../README.md#week13)　/　[环境与运行](../docs/setup.md)　/　[指标](../docs/metrics.md)　/　[本周数据字典](../docs/data.md#w13)

# 第 13 周 · SmolVLM 与双语选槽

**给同一张图换一条指令，机械臂能换目标吗？** 四个槽都有真实碰撞网格，布局按颜色排列留出。用 96 张 SCARA 画面微调语言解码器，SO-101 上英文单色选对 532/576。再按同图、同句式分组，四个目标全选对的只有 105/144 组。单条命中率和整组一致性回答不同问题。

[![SO-101 的同一张图，四条指令分别把工件放入红、绿、蓝、黄四个槽](../week13/actions.png)](../week13/actions.mp4)

[英文单色模型卡](adapter/README.md) · [英文干扰色模型卡](contrast/README.md) · [双语模型卡](bilingual/README.md)

## 从四个候选词构造动作

输入是取料前 320 × 320 的俯视 RGB 和一条指令。冻结 [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) 的视觉编码器与连接层。关闭图像切片，处理到 512 × 512，缓存每帧的 64 个视觉 token。语言解码器读入图文与位置选项，从最后有效位置的隐藏向量取四个候选的词表分数。训练为四分类交叉熵，执行取最大值。

| 候选 | 数组索引 | 图像方位 | 相对标称放料点 XY（mm） |
| --- | ---: | --- | --- |
| A | 0 | 左上 | −29，+67 |
| B | 1 | 右上 | +44，+67 |
| C | 2 | 左下 | −29，−17 |
| D | 3 | 右下 | +44，−17 |

每个动作的偏航均为零。推理不读颜色排列、平台编号和位姿真值，不手工解析关键词。下游用已标定的目标、平台逆解、插值和伺服执行。模型无法拒绝缺色或歧义指令。

## 划分、训练与对照

四种颜色各出现一次。枚举 24 种排列，以循环换色分组，训练、验证、测试的排列不重合，各组内位置平衡。每台测试 48 图，其中 24 张的夹具整体平移每轴 ±1 mm，24 张扩大到 ±3.5 mm 并叠加平移、旋转、模糊和噪声。每图四个目标、三种英文句式。只在 SCARA 拟合参数和选轮。

| 划分 | 图像数 | 指令与动作对 | 变化 |
| --- | ---: | ---: | --- |
| 训练 | 96 | 768 | 16 种排列，每张图四个目标、两种英文句式 |
| 验证 | 8 | 64 | 留出四种排列，按最低验证损失选权重 |
| 测试 · SCARA | 48 | 576 | 四种新排列，每张图四个目标，一种已见和两种新句式 |
| 测试 · SO-101 | 48 | 576 | 匹配同一批配色、工位偏差与光学扰动，更换机械臂 |

零样本、线性探针和 LoRA 都用相同四个候选。探针在冻结的 576 维特征上拟合线性层，只用训练集估计归一化参数。LoRA 训练 30 层文本解码器的 Q/V 增量，秩 8、α=16、dropout 0.05，共 460,800 个可训练参数。底座 BF16，AdamW，余弦退火，批量 24，依据 SCARA 验证交叉熵最低值保存。

![零样本、线性探针、LoRA 与图像及语言消融的对照](../week13/grounding.png)

| 第一阶段方法 | SCARA 选对 | SO-101 选对 | SCARA 指定槽落座 | SO-101 指定槽落座 |
| --- | ---: | ---: | ---: | ---: |
| 零样本，限制同一动作词表 | 24.7% | 24.5% | 24.0% | 24.5% |
| 冻结多模态特征，训练线性探针 | 54.0% | 44.4% | 53.0% | 44.4% |
| LoRA | **95.8%** | **92.4%** | **93.8%** | **92.4%** |
| LoRA，图像替换为纯灰 | 25.0% | 25.0% | 24.3% | 25.0% |
| LoRA，改用不含颜色的统一指令 | 25.0% | 25.0% | 24.5% | 25.0% |

移除图像或把文字改成不含目标颜色的统一指令，准确率都回到 25%。这验证当前任务对两种输入的依赖，未验证开放词汇推理。

每张图从同一抓取快照出发，把 A–D 各执行一次，共 [384 个物理分支](physics.csv)。选中动作固定后，句式不会改变轨迹，因此多条请求可以复用分支。SCARA 有 188/192 个分支落座，SO-101 为 192/192。SCARA 的 552 次正确选择中 540 次落入指定槽，SO-101 误差都来自选槽。分支数和语言评测条数不能相加。

## 从英文单色到中英文干扰色

| 阶段与适配器 | 训练对数 | 轮次 / 选中 | 训练耗时 | 记录 |
| --- | ---: | ---: | ---: | --- |
| [英文单色](../week13/adapter) | 768 | 12 / 6 | 67.2 s | [训练曲线](../week13/training.csv) · [环境](../week13/runtime.json) |
| [英文干扰色](../week13/contrast) | 1,152 | 5 / 5 | 46.8 s | [训练曲线](../week13/contrast_training.csv) · [环境](../week13/contrast_runtime.json) |
| [中英混合](../week13/bilingual) | 2,304 | 5 / 5 | 104.9 s | [训练曲线](../week13/bilingual_training.csv) · [环境](../week13/bilingual_runtime.json) |

第二阶段载入第一阶段选中的参数，保留单色表达并添加先说目标或先排除其他颜色两种英文模板。SO-101 干扰色指令从 308/384 增至 334/384，中文单色仅 50/192。第三阶段继续训练同一组参数，混合英文、两种中文单色与一种先排除干扰色的中文模板。三套适配器各自可直接加载到基座。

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

在[双语配对测试](bilingual_scores.csv)里，SO-101 新中文单色从 48/192 增至 167/192，英文单色维持 185/192。中文目标在前只对 85/192，目标在后 143/192。两组同时改变措辞和顺序，不能分离因果。第 152 帧「我要绿色那个，不是蓝色的。」会选到 C 的蓝色而非 D 的绿色。该组 107 次错误中 51 次选中被排除色，另 56 次选到未提及的颜色。

语言扩展沿用测试画面。第二阶段同一检查点在[英文扩展测试](language_scores.csv)和双语配对中的中文单色为 50 和 49 次命中。批次组成与补齐长度不同，具体原因未确定，引用时应带上评测表。

## 从根目录复现

需要 CUDA、[VLA 依赖](../requirements-vla.txt)和 SO-101 资产。首次自动下载固定基座至 `.venv/smolvlm`，也可用 `SMOLVLM_PATH` 指向同版本本地目录。单例输出里的 `Selected fixture only` 仅检查**所选位置**是否稳定，语义对错需与标签比较。

```bash
.venv/bin/python -m pip install -r requirements-vla.txt
.venv/bin/python so101.py
.venv/bin/python vla_eval.py --frame 152 --instruction "Place the part in the blue socket."
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
.venv/bin/python -m unittest -v test_vla
```

完整流程按顺序覆盖图像、标签、物理分支、权重及报告。只做英文首阶段批量评测可直接执行 `vla_eval.py`。两个语言扩展命令会训练并覆盖对应检查点。耗时表不含下载、视觉编码和物理仿真。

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

[画面](images.npz) · [第一阶段标签](labels.csv) · [线性探针](probe.npz) · [预测](predictions.csv) · [首阶段汇总](scores.csv) · [干扰色逐条](language.csv) · [双语逐条](bilingual.csv)

## 实现与测试

[vla_cell.py](../vla_cell.py) · [vla_physics.py](../vla_physics.py) · [vla_model.py](../vla_model.py) · [vla_train.py](../vla_train.py) · [vla_eval.py](../vla_eval.py) · [vla_language.py](../vla_language.py) · [vla_video.py](../vla_video.py) · [plot_vla.py](../plot_vla.py) · [test_vla.py](../test_vla.py)

---

[第 12 周 · 主动感知、复查与 DAgger](../week12/README.md)　·　[第 14 周 · 连续位姿、松爪与编码器反馈](../week14/README.md)
