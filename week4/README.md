[实验索引](../README.md#week4) · [数据字典](../docs/data.md#w4) · [判分](../docs/metrics.md) · [运行环境](../docs/setup.md)

# 第 4 周 · 让小型 CNN 从专家示范中学会横向纠偏

**先找出 57 次收益来自哪里。** 五组各 60 条脚本，增强 CNN 落座 283/300，做过亮度归一化的几何法为 226/300。两者在四组里的落座数完全相同，全部差距都出在工件变成琥珀色的一组。为了检验模型能否同时应付多种变化，本周还用新脚本做了追加对照。

## 用同一工况检查视觉决策

从仓库根目录执行。已有依赖时可直接从第二行开始。[基础权重](plain.npz)与[增强权重](aug.npz)都随仓库保存。`--view` 可查看物理场景，曝光、平移等图像变化施加在送往控制器的输入上。

```bash
.venv/bin/python -m pip install -r requirements-cnn.txt
.venv/bin/python benchmark.py --case 10 --domain amber --method geometry
.venv/bin/python benchmark.py --case 10 --domain amber --method aug
.venv/bin/python benchmark.py --case 6 --stress --method warm
```

在琥珀色工况 10，原几何颜色条件筛不出工件。增强模型先要求 −2.623 mm，再要求 +0.970 mm，实际松爪误差约 +0.123 mm。读[逐帧动作](actions.csv)时按 `case, domain, method` 选取同一回合，再按 `time_s` 查看动作和目标。终态写在[回合表](rollouts.csv)。

## 专家输出什么，网络学什么

[采集程序](../demos.py)让第 3 周 `servo` 在 4.00、4.55、5.10 s 观察斜视图。每次保留限幅前的 `标记 X − 工件 X` 和有效性。首两帧后已决定拒放的轨迹不再生成第三帧。看不见标记时仍训练分类分支，屏蔽位置损失，避免把缺失值解释成已经对准。

轨迹先划分，再拆成图像。训练与验证没有共用轨迹，也检查了完全相同的裁剪图。起始位置 ±7 mm、途中两次位移分别 ±9 和 ±5 mm、标定平移 ±7 mm。按 55%、25%、12%、8% 抽取无遮挡、部分遮挡、暂时全挡和持续全挡。

| 数据划分 | 完整轨迹 | 悬停观测 | 有效偏差标签 | 不可见 |
| --- | ---: | ---: | ---: | ---: |
| 训练，种子 401 | 1,200 | 3,494 | 3,148 | 346 |
| 验证，种子 402 | 200 | 582 | 525 | 57 |

[示范数组](expert.npz)保存模型输入，[帧标签](labels.csv)记录投影坐标和专家输出，[轨迹表](episodes.csv)记录整条运动脚本。先通过 `frame` 定位图，再用 `episode` 找到同次抓放的其他帧。随机打散帧后再分训练与验证会让相邻画面泄漏到验证集。

## 2,405 个参数怎样估计位置

![四张专家示范裁剪图、两种 CNN 的验证误差曲线和选中权重](../week4/learning.png)

[网络与训练代码](../imitate.py)把工件带和标记带拼成宽 64、高 48 的 RGB 图。两层 3 × 3 卷积提取局部特征，两层 1 × 1 卷积输出三个通道。对上、下各 24 行的两个位置区域分别做空间 softmax，按列累加得到概率分布，求相对 31.5 列的期望位置。两个可学习比例将位置换算成毫米后作差。第三通道在标记带取最大响应，转换成可见概率。低于 0.5 的帧交给外层等待或拒放。

- **基础版** 保持原图。**增强版** 叠加 0.45–1.25 倍整体亮度、0.75–1.25 倍通道增益和归一化空间标准差 0.012 的高斯噪声。两版都未加入图像平移。
- **损失** 为有效帧上的 Smooth L1（β = 0.5）加 0.5 倍可见性二元交叉熵。不可见帧的分类权重为 4。回归分母只含有效帧。
- **优化与选择** 使用 AdamW、批大小 128，学习率从 0.004 余弦降至 0.00015。种子 41、42、43 各跑 40 轮，每版选验证损失最低的种子与轮次。

| 选中权重 | 种子 / 轮次 | 验证偏差 MAE | 绝对误差 P95 | 可见性误判 |
| --- | ---: | ---: | ---: | ---: |
| [基础 CNN](../week4/plain.npz) | 43 / 40 | 0.0259 mm | 0.0609 mm | 0/582 |
| [增强 CNN](../week4/aug.npz) | 41 / 39 | 0.0201 mm | 0.0455 mm | 0/582 |

位置误差基于 525 个可见帧，可见性基于全部 582 帧。[训练曲线](training.csv)与[设备记录](training.json)给出六次训练的详细信息。RTX 3060 上共 43.34 s，峰值已分配显存 365 MiB。这里测量的是逼近专家的误差，闭环误差还取决于机械运动和后续观测。

## 分开改变画面和运动

固定 B 结构、两处摩擦 0.5、步长 0.25 ms。所有策略先用几何初定位，悬停时最多两次横移，每次上限 10 mm，下降前门槛 1 mm，本周关闭低位复核。种子 403 生成 60 条脚本，交叉五组条件和四种策略，共 1,200 条回合。

![四种策略在五种条件下的落座次数，以及同一工况首次悬停时的相机图像](../week4/generalization.png)

| 策略 | 常规 | 暗光 | 琥珀色 | 画面平移 | 夹具位移放大 | 合计 | 拒放 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始几何 | 95.0% | 0% | 0% | 95.0% | 91.7% | 169/300（56.3%） | 131 |
| 亮度归一化＋几何 | 95.0% | 95.0% | 0% | 95.0% | 91.7% | 226/300（75.3%） | 74 |
| 基础 CNN | 95.0% | 33.3% | 95.0% | 95.0% | 91.7% | 246/300（82.0%） | 54 |
| 增强 CNN | 95.0% | 95.0% | 95.0% | 95.0% | 91.7% | **283/300（94.3%）** | 17 |

- **暗光** 将亮度缩到 0.38–0.72 倍。以最大通道归一到 255 后，几何法从 0/60 回到 57/60。增强相对基础 CNN 多成功的 37 次也全来自这组。
- **换色** 把 RGB 从 (1, 0.35, 0.03) 换到 (1, 0.72, 0.06)，破坏 `R > 1.6G` 的工件规则。两版 CNN 都通过 57 次，增强后松爪 MAE 从 0.271 降至 0.121 mm。
- **画面平移** 水平 ±28 px、竖直 ±30 px，超出边界的部分复制边缘。四者都通过 57 次。几何与增强 CNN 的 MAE 分别为 0.185、0.231 mm。
- **位移放大** 把夹具两段移动放大到 1.65 倍，四者都通过 55 次。增强模型五组合计 17 次拒放，其中 10 次持续看不见，5 次首帧被挡后行程不足，2 次用尽纠偏机会。

用[主测汇总](scores.csv)和[追加汇总](stress_scores.csv)核对结果。下面从原始回合重算拒放与误差，空白松爪误差不作零处理。

```python
import csv
from collections import defaultdict
from statistics import mean
groups = defaultdict(list)
with open("week4/rollouts.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["method"] == "aug":
            groups[r["domain"]].append(r)
for domain, rows in groups.items():
    errors = [abs(float(r["release_error_mm"])) for r in rows if r["release_error_mm"]]
    print(domain, len(rows), sum(r["outcome"] == "ok" for r in rows),
          sum(r["outcome"] == "reject" for r in rows), round(mean(errors), 3))
```

## 看过换色失败后再做一次压力测试

![组合压力测试的落座次数与每次松爪时的横向绝对误差](../week4/stress.png)

冻结 CNN，新增 `warm` 规则，将工件阈值放宽到 `R > G`。种子 404 另取 60 条脚本，同时施加四种变化。原几何与亮度归一化几何均全拒放，基础 CNN 通过 13 次，增强版 49 次，暖色规则 51 次。后两者共同成功 48 次，各自额外成功 1 和 3 次。新规则利用了已知色系，需与原始五组分开报告。

[追加动作](stress_actions.csv)中工况 6 的基础 CNN 估计仅剩 0.679 mm。[追加回合](stress_rollouts.csv)却显示松爪偏差 3.018 mm，最后由导轨引回。增强 CNN 和暖色规则分别偏 0.120 和 0.155 mm。只计最终成败会漏掉这种差距。

## 重建示范、训练和评测

下列命令将更新同名产物。只评测已有权重可从第三行开始。[评测器](../benchmark.py)分别生成主测和追加记录，[绘图脚本](../plot_imitation.py)读取两套结果，最后一行运行[回归测试](../test_imitation.py)。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python demos.py --jobs 6
.venv/bin/python imitate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python benchmark.py --jobs 6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python benchmark.py --stress --jobs 6
.venv/bin/python plot_imitation.py
MUJOCO_GL=egl .venv/bin/python -m unittest -v test_imitation
```

历史独立复跑的 1,500 个装配标签和 4,086 个动作类别一致，目标坐标最大差约 0.0012 mm。比较设备或库版本时，可先检查离散结果，再定位连续值偏差最大的帧。

---

[← 第 3 周 · 动态夹具与释放前复查](../week3/README.md)　·　[第 5 周 · 置信度融合与相机偏差 →](../week5/README.md)
