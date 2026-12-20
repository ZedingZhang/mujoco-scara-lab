[项目首页](../README.md#week14)　/　[环境与运行](../docs/setup.md)　/　[指标](../docs/metrics.md)　/　[本周数据字典](../docs/data.md#w14)

# 第 14 周 · 连续位姿、松爪与编码器反馈

**从选槽到精确放置还缺局部几何。** 把同一块板随机移动和旋转，再独立扰动四个槽的位置与方向。SO-101 上固定坐标有 82.0% 的落座率，却只有 2.0% 在释放时同时达到 1 mm、1°。选槽后用共享局部 CNN 回归，两个指标分别达到 91.4% 和 90.2%。

[![同一条中文指令下，SO-101 在四种策略中松爪前与退爪后的工件位置](../week14/example.png)](../week14/continuous.mp4)

第 459 帧，指令为「把零件送到蓝色位置」。固定坐标松爪时差 7.22 mm 和 7.03°，接触引导后仍落座。先选槽再回归得到 0.76 mm 和 0.35°。最右列额外注入航点偏差后读关节反馈，不能用它直接替代左侧无扰动对照。

## 测试时有哪些可用信号

冻结 [SmolVLM 双语适配器](../week13/bilingual/README.md)，从单张 320 × 320 俯视 RGB 和文本提取 576 维图文向量、四个候选分数。低位不开第二次相机。另一个网络根据三轴剩余误差绝对值和高低位标志预测打开概率，0.5 为阈值。垂直运动、逆解、轨迹和夹持由程序执行。

| 策略 | 目标位姿如何生成 |
| --- | --- |
| 固定坐标 `discrete` | 取分数最高的槽，使用原有标称 XY 和零偏航 |
| 直接回归 `direct` | 多层感知机将 576 维图文特征直接映射到三个连续量 |
| 空间加权 `spatial` | 共享 CNN 从四个固定裁剪窗口预测各槽相对标称位置的连续偏差。图文特征修正四个候选分数，温度 0.5 的 softmax 对四个位姿加权求和 |
| 选槽＋局部回归 `hard` | 用原始 A–D 分数选一个槽，采用同一 CNN 对该槽预测的连续位姿 |

局部窗口固定在四个标称中心，每个宽 136、高 144 像素。RGB 最大值减最小值，再除以最大值加 20 得到归一化色度，下采样到 68 × 72。共享 CNN 估计各槽相对标称姿态的偏移。`spatial` 给四个位置作软加权，`hard` 使用原始候选里分数最高者的局部预测。初次指令相对悬停点，复查时用预测目标减去末端位姿。

## 训练集和外推范围

| 划分 | 平台 | 图像 / 请求 | 工位变化 |
| --- | --- | ---: | --- |
| 训练 | SCARA | 320 / 1,280 | 16 种配色排列，每轴平移 ±4 mm，板旋转 ±5° |
| 验证 | SCARA | 32 / 128 | 另 4 种排列，常规扰动 |
| 常规测试 | 每台 | 32 / 128 | 剩余 4 种排列，常规扰动 |
| 扩大扰动测试 | 每台 | 32 / 128 | 同一组测试排列，每轴平移 ±5 mm，板旋转绝对值 5–7°，增加模糊、噪声和亮度变化 |

每个槽独立增加每轴 ±0.75 mm、偏航 ±1.5° 的小扰动。过滤超出两平台共同工作区或侵占取料空间的布局。扩大组除板运动外，还用 0.8 像素高斯模糊、标准差 4 的像素噪声和 0.72–1.15 倍亮度。同图包含同一语言的四个目标，两台共用配对场景。总共 480 张图、1,920 条请求。测试模板未参与本周训练，语言任务与前一周相关。

同时训练直接、加权、四槽局部位姿的三项 Smooth L1 和松爪二分类。用 AdamW，每批 16 图、64 条请求，种子 1413。每 100 步根据加权策略的验证平均距离与偏航误差之和选轮，所有方法共用第 1,500 步。局部策略多用图像细节和每槽监督，直接回归未独立调参。

[314,923 个可训练参数](runtime.json)在 RTX 3060 上更新约 6.60 s，另需约 54 s 提取图文特征。验证集直接回归误差为 2.526 mm、1.072°，加权回归为 0.134 mm、0.054°。这是目标预测误差，下面改看物理执行。

## 释放与落座的判分

每台测试 256 次，其中常规和扩大扰动各 128 次。松爪前仍持件、发出释放指令，工件相对指定槽 XY 距离和偏航绝对误差分别不超过 1 mm 和 1°，才计双达标。退爪后最后一秒 200 次检查全部通过才计稳定落座。两者分开统计，全部错槽都留在分母。

| 策略 | SCARA 落座 | SCARA 双达标 | SO-101 落座 | SO-101 双达标 |
| --- | ---: | ---: | ---: | ---: |
| 固定坐标 | 86.3% | 2.3% | 82.0% | 2.0% |
| 直接回归 | 67.6% | 0.8% | 44.5% | 0.0% |
| 空间加权 | 93.4% | 89.8% | 87.9% | 85.2% |
| **选槽＋局部回归** | **96.5%** | **95.3%** | **91.4%** | **90.2%** |
| 真值目标对照 | 100% | 100% | 100% | 100% |

![常规与扩大扰动下的指定槽稳定落座率和松爪前双达标率](../week14/precision.png)

**平均坐标为什么会偏？** 水平方向相邻标称中心差 73 mm。给邻槽 2% 权重已可能产生 1.46 mm 偏差。从加权换为选槽，27 条由超差变达标，没有反向变化。其中 19 条原先最高权重已给对槽。两者还改变了分数修正，无法把差异完全归于平均。

按同图四条指令配对重采样 10,000 次，选槽相对加权的双达标增量为 SCARA +5.47 个百分点（95% 区间 +2.73 至 +8.59）、SO-101 +5.08（+2.73 至 +7.81）。区间反映固定权重下的场景变化。

**为什么要同时看均值和尾部？** 选槽＋局部回归在两平台的 XY 中位数为 0.350 和 0.328 mm，偏航为 0.069° 和 0.113°。分别选错 9、22 次，包含错槽后 XY 均值变成 3.49 和 7.38 mm。SO-101 的 P95 达 73.21 mm，只看选对的 234 次则均值为 0.339 mm。SO-101 双达标从常规 93.8% 降至扩大组 86.7%。

## 注入偏差，在线读取关节

第一次航点的 X、Y 各加入随机正负 1–3 mm，偏航加入 1.5–4°，再按共同工作空间限幅。相同场景共享扰动。闭环读取六个关节量作正解，SO-101 按每圈 4,096 格量化。模型未收到注入量、实际工件位姿或目标真值。若继续夹持，抬高 10 mm 后修正，每轴最多 5 mm、偏航 6°，最多纠偏两次。

| 选槽＋局部回归 | SCARA 双达标 | SO-101 双达标 | 两平台合计落座 | 仿真周期 SCARA / SO-101 |
| --- | ---: | ---: | ---: | ---: |
| 无额外航点偏差 | 244/256 | 231/256 | 481/512 | 9.26 / 9.20 s |
| 加偏差，直接松爪 | 0/256 | 0/256 | 481/512 | 9.26 / 9.20 s |
| 加偏差，编码器纠偏 | **244/256** | **230/256** | **481/512** | 10.86 / 10.80 s |

![两台机械臂的松爪前实际工件误差散点图，编码器反馈恢复了 474 条请求的精度](../week14/feedback.png)

复查增加 1.60 s。受扰后恢复 474/512 次双达标，38 次超差里 31 次是选错槽。编码器可以估计末端位置，无法判断语义目标或工件在爪内的滑移。加权策略在同样偏差下，读编码器得到 230、217 次双达标。以已发受扰指令作为当前位姿的理想参照则是 230、218 次。

**夹爪模型还有独立风险。** 384,000 条训练状态来自规则，只有低位、平移残差 ≤ 0.6 mm 且偏航 ≤ 0.75° 才允许开爪。[另测 10,000 条状态](jaw.csv)，高位 2,001 次均保持，低位应保持的 6,307 次中误开 162 次，允许释放的 1,692 次中打开 1,481 次。完整回放覆盖状态较窄，不能据此验证硬件保护。

## 从根目录复现

默认第 416 帧的绿色位置为 D。`--expected` 只传给评分端。可用 `--method spatial` 或 `--method direct` 换动作头。

```bash
.venv/bin/python -m pip install -r requirements-vla.txt
.venv/bin/python so101.py
.venv/bin/python continuous_demo.py --inject
.venv/bin/python continuous_demo.py --frame 459 --instruction "把零件送到蓝色位置。" --expected D --inject
.venv/bin/python -m unittest -v test_continuous
```

完整复现使用[动作头](policy.npz)、[特征](features.npz)和[图像](images.npz)等同名路径，重新生成会覆盖。总共 512 条请求 × 10 个条件，含 [6 个预计算分支](runs.csv)、[加权在线分支](encoder.csv)、[硬选槽两分支](hard_encoder.csv)和[真值参照](oracle.csv)，合计 5,120 次。`scores.csv` 的 `correct` 按最终指令离哪个真实槽最近估计。检查模型真正的选槽请读 [routing.csv](routing.csv)。

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python continuous_data.py
.venv/bin/python continuous_features.py
.venv/bin/python continuous_train.py
.venv/bin/python continuous_actions.py
.venv/bin/python continuous_sim.py --oracle --jobs 8
.venv/bin/python continuous_sim.py --jobs 8
.venv/bin/python continuous_encoder.py --jobs 4
.venv/bin/python continuous_encoder.py --hard --jobs 8
.venv/bin/python continuous_report.py
.venv/bin/python plot_continuous.py
.venv/bin/python continuous_video.py
```

[目标与指令](labels.csv) · [航点](actions.csv) · [低位记录](hard_checks.csv) · [汇总](scores.csv) · [配对区间](effects.csv)

## 实现与测试

[continuous_data.py](../continuous_data.py) · [continuous_features.py](../continuous_features.py) · [continuous_model.py](../continuous_model.py) · [continuous_train.py](../continuous_train.py) · [continuous_actions.py](../continuous_actions.py) · [continuous_sim.py](../continuous_sim.py) · [continuous_encoder.py](../continuous_encoder.py) · [continuous_demo.py](../continuous_demo.py) · [continuous_video.py](../continuous_video.py) · [continuous_report.py](../continuous_report.py) · [plot_continuous.py](../plot_continuous.py) · [test_continuous.py](../test_continuous.py)

---

[第 13 周 · SmolVLM 与双语选槽](../week13/README.md)　·　[第 15 周 · 动作块、ACT 与 Flow Matching](../week15/README.md)
