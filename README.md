# MuJoCo SCARA Lab · 从机械抓放到多步装配

**让机械臂在现场变化时知道该继续、该重试，还是该停下来。** 仓库记录了 19 周装配仿真实验。最初的任务是把一块 30 × 20 × 12 mm 的工件放进两条导轨。最新的任务需要读懂三件工单，依次完成取件、搬运、避障、选槽和放置。工位可能封路，夹爪可能抓空，落座的工件也可能被质检退回。

[第一次运行](#start) · [模型与分工](#models) · [最新实验](#week19) · [实验索引](#weeks) · [环境与排错](docs/setup.md) · [架构与源码](docs/architecture.md) · [指标定义](docs/metrics.md) · [数据字典](docs/data.md)

[![SCARA 搬运同一件工件，左侧使用连续视觉通过横穿障碍，右侧去掉帧间差分后发生接触](week18/example.png)](week18/cross.mp4)

[观看第 18 周的双帧与单帧对照](week18/cross.mp4) · [查看第 19 周改序后重试的逐轮记录](week19/README.md) · [查看 SO-101 上三种动作头的同步回放](week15/chunks.mp4)

## 当前系统怎样工作

以「依次送到蓝、绿、红槽，遇到占用可以改序」为例。第 19 周的 02 号工单中，蓝槽先通过。机械臂夹着下一件工件遇到挡板，本地策略请求改派。高层选择红槽，红槽通过后再补绿槽。第一次补绿槽时，工位在最后一次拍照之后移动，实测偏差 2.452 mm。高层保留蓝、红的完成记录，只重试绿色。第二次误差降到 0.155 mm，整单完成。

| 层次 | 它看到什么 | 它决定什么 | 在哪里核对 |
| --- | --- | --- | --- |
| 工单规划与记忆 | 初始工位图、三色工单、上次记忆、本次回执 | 剩余计划、首项、等待或停机 | [交互协议](astra_session.py) · [本地规划网络](mission_model.py) |
| 选槽 | 四槽图和目标颜色 | A 左上、B 右上、C 左下、D 右下之一 | [选槽结果](week19/grounding.csv) |
| 抓取与搬运 | 连续侧视图、六个关节读数、技能编号 | 每 100 ms 选择直行、绕行、保持、局部重抓或向上请求 | [快层策略](reflex.py) · [搬运仿真](reflex_sim.py) |
| 放置 | 目标槽、参考图、实时俯视图 | 图像配准、局部姿态估计、更新 XY 与偏航航点 | [双频控制](dual_rate.py) · [动作执行](chunk_sim.py) |
| 执行与质检 | 关节指令、工件和槽的仿真状态 | 插值、逆运动学、接触积分、松爪精度与持续落座判定 | [工单循环](reflex_live.py) · [判分手册](docs/metrics.md) |

高层只在任务边界和异常回执到来时重新决策。快层由项目训练的网络、视觉特征、规则与控制器共同组成。工件姿态真值用于质检，高层只接收结果。每个新零件从同一工位条件重新抓取，已经完成的任务保存在记忆中。工单模拟了连续派工，未模拟多个零件永久占据各槽后的堆积。

<a id="models"></a>

### 当前使用的 VLM 和 VLA

VLM 是视觉语言模型，负责理解工位和任务。VLA 指从视觉、语言任务和机器人状态到动作的策略。仓库将这个过程拆成多个可独立训练、检查和替换的模块。要判断某次试验实际运行了什么，先看入口和模式。

| 实验与入口 | 使用的模型 | 输入与输出 |
| --- | --- | --- |
| [第 13 周图文选槽](week13/README.md) | SmolVLM-256M-Instruct，按阶段加载[英文单色](week13/adapter/README.md)、[英文干扰色](week13/contrast/README.md)或[双语](week13/bilingual/README.md) LoRA | 给一张工位图和一句话，选 A、B、C、D 中的一个位置 |
| [第 17–18 周本地规划](week17/README.md) | 同一基座分别加载[规划适配器](week17/planner/README.md)和双语适配器，每份 LoRA 各 460,800 个参数 | 一路写回三位任务记忆、生成计划，另一路绑定颜色与槽位 |
| [第 19 周会话规划](week19/README.md) | 本次记录使用 Codex 中的 GPT-6.3 Astra。另有两种本地 SmolVLM 对照 | 首轮读图并绑定四色，随后结合工单和回执给出记忆及计划。会话模型权重不在仓库中 |
| [第 18–19 周即时搬运](week18/README.md) | [技能嵌入和多层感知机](reflex.py)，16,255 个参数，外加独立的暂停规则 | 侧视图提取障碍位置与宽度，结合上一帧、关节运动学和技能，从七个反应中选择一个 |
| [第 16–19 周局部放置](week16/README.md) | [局部卷积网络](continuous_model.py)与 [MLP 动作头](week15/mlp.npz)，配合图像配准、插值和解析逆解 | 选中槽的局部偏差转成 16 个航点，执行中按当前相位和新观测更新 |

单独研究动作生成时，[第 15 周](week15/README.md)还提供 ACT 和 Flow Matching。三种主动作头在 512 条请求上的落座和双达标判定逐条相同，沿途轨迹、平滑度和采样多样性有差别。后续多步工单使用 MLP 路径。现场每 100 ms 更新局部动作，SCARA 每 5 ms 更新关节指令，高层在任务切换和异常时介入。

<a id="week19"></a>

## 第 19 周的配对结果

[完整实验报告](week19/README.md) · [64 张工位图](week19/rgb/) · [按场景汇总](week19/scores.csv) · [每单结局](week19/trials.csv) · [同输入决策对比](week19/matched.csv)

每种方法执行同样的 64 单。48 单要求按规则做完三项，16 单故意制造持续失败，要求在重试耗尽时主动停机。两类任务分开计算。

| 高层方案 | 首次四色定位 | 要求完成的工单 | 要求主动停机的工单 |
| --- | ---: | ---: | ---: |
| SmolVLM-256M，重试时联合复核 | 247/256 | 30/48 | 8/16 |
| SmolVLM-256M，从首轮开始联合选槽 | 256/256 | 30/48 | 8/16 |
| GPT-6.3 Astra，Codex 会话交互 | 256/256 | **38/48** | **16/16** |

**收益集中在改序后的失败恢复。** 三组同时完成 30 单，另有 8 单仅 Astra 完成。它们都有一次封路和一次补做时的退回。增强小模型的选槽后，定位已经全对，仍会把第二项的失败写到第三项。三组都没完成的 10 单全部来自较大扰动，Astra 组这 10 单的偏航误差都超过 1°。样本只覆盖四种留出的颜色布局和四种工单顺序。

**如何理解速度。** 第 19 周由当次 Codex 会话直接读图和作答。本地脚本提供交互、回放和小模型推理。批量测试统一模拟 200 ms 保持。单独的[计时工单](week19/timed/astra/events.csv)在封路时等了约 3.12 秒才收到回复，包含工具与会话往返。100 ms 是快层的仿真采样周期，不能用来描述整套系统的推理耗时。项目没有无人值守的 GPT 服务或实体机械臂接入。

<a id="start"></a>

## 快速开始

### 只用 Python 标准库查结果

从仓库根目录运行。最后两个数对分别是完成任务和停机任务的分子、分母。只读已有 CSV 即可，不需要显卡、ROS 或模型权重。

```bash
python3 - <<'PY'
import csv
with open("week19/scores.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["condition"] == "all":
            print(r["method"], r["complete"], "/", r["to_complete"],
                  r["correct_stop"], "/", r["to_stop"])
PY
```

### 在本机执行第一对抓放

已有项目目录时从建立环境开始。以下命令面向 Linux、Python 3.12 和可用的 EGL 渲染环境。已安装依赖时只需最后两行。

```bash
git clone https://github.com/ZedingZhang/mujoco-scara-lab.git
cd mujoco-scara-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --mode fixed --offset 6
./run.sh --mode rgb --offset 6
```

夹具沿世界 X 轴正向偏移 6 mm。两次使用同一机械结构和运动轨迹生成器。固定目标的参考输出为 `release_error_mm=-6.0`、`unseated`。根据单帧绿色标记定位时约为 `+0.005 mm`、`ok`。先看正负号、数量级和结果分类，再看小数位。[启动器参数与排错](docs/setup.md#base)解释了如何改变入口、摩擦和积分步长。

[![固定目标与根据绿色标记更新目标的装配结果](preview.png)](demo.mp4)

[播放基础演示](demo.mp4) · [查看机械臂与相机模板](scara.xml) · [读抓放实现](arm.py) · [验证 189 个工况](week1/README.md)

### 只做一件事，检查语言定位和运动

准备好[学习环境和 SO-101](docs/setup.md#assets)后，从以下两个单例入手。第一条使用第 13 周帧 152，绿色槽在右下 D。第二条改用第 14 周工位图库，默认帧 459 的蓝色槽在右下 D。两条指令各自对应一张已知图像。

```bash
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
.venv/bin/python chunk_live.py --method flow
```

先将输出位置与标签对照，再查看松爪误差和落座。第一条的 `Selected fixture only` 只检查所选槽。第二条的 `flow` 可以换成 `mlp` 或 `act`，同一条请求可比较三条运动路线。

### 用本地权重运行整单

按[学习环境](docs/setup.md#cuda)准备 CUDA、BF16 和 VLA 依赖。第一次加载 SmolVLM 可能下载固定版本的基座。前两条工单命令会在线规划，后两条用已记录的 Astra 决策重新执行物理仿真。输出放在新建的临时目录中。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python reflex_live.py --scene wall
.venv/bin/python reflex_live.py --scene wall --policy strict
out=$(mktemp -d)
.venv/bin/python astra_eval.py replay --source week19/timed --transcript week19/timed/astra --timed --out "$out/replay"
cat "$out/replay/orders.csv"
```

灵活单会改派，严格单先等待，再做原目标。最后一条回放的原顺序是 `blue green red`，完成顺序是 `blue red green`。要换一张图，让当前会话真正生成新决策，按[第 19 周交互步骤](week19/README.md#interactive)使用 `prepare` 与 `session`。如需重建已有三组工位与统计，请用[从固定种子复现整批对照](week19/README.md#rebuild)的命令。

<a id="weeks"></a>

## 十九周实验索引

每周页面都给出实验动机、控制变量、数据入口、复现命令与已知局限。按研发顺序从几何和接触读起，或直接按故障定位。

### 一到五周 · 工件为什么没有落座

<a id="week1"></a>

**第 1 周**　[接触步长与结果翻转](week1/README.md)　同样的松爪位置，积分步长改变了哪次碰撞？从 567 次回放找出五个翻转工况。　[接触分解图](week1/contact.png) · [基准表](baseline.csv)

<a id="week2"></a>

**第 2 周**　[夹具设计与资产校验](week2/README.md)　检查碰撞网格和实际摩擦，再用最差条件比较入口几何。　[筛选结构 STL](week2/selected.stl)

<a id="week3"></a>

**第 3 周**　[动态夹具与释放前复查](week3/README.md)　夹具在第一次观察后移动，比较重新拍照、横移和拒放。　[恢复视频](week3/recovery.mp4)

<a id="week4"></a>

**第 4 周**　[单轴 CNN 模仿学习](week4/README.md)　从几何专家生成示范，检查光照与颜色变化如何影响误差。　[闭环评测器](benchmark.py)

<a id="week5"></a>

**第 5 周**　[置信度融合与相机偏差](week5/README.md)　分开看模型分歧、两路共同犯错和选择性释放。　[旋转对照图](week5/rotation.png)

### 六到八周 · 加入接触、通信与第二台机械臂

<a id="week6"></a>

**第 6 周**　[接触探测与残差 PPO](week6/README.md)　视觉初值不可靠时，试探接触能否带来可执行的方向信息？　[接触慢放](week6/touch.mp4)

<a id="week7"></a>

**第 7 周**　[ROS 2 与延迟注入](week7/README.md)　区分主机往返时间和仿真内人为延迟，观察旧图像引发的错误。　[消息时序图](week7/latency.png)

<a id="week8"></a>

**第 8 周**　[SO-101 迁移与关节审计](week8/README.md)　更换运动链、夹爪和关节周期，复查策略与仿真适配之间的边界。　[换臂回放](week8/so101.mp4)

### 九到十二周 · 从单轴到平面位姿

<a id="week9"></a>

**第 9 周**　[四面夹具与平面纠偏](week9/README.md)　同时控制 X、Y 和偏航，比较一次修正和多次复查。　[平面纠偏视频](week9/pose.mp4)

<a id="week10"></a>

**第 10 周**　[无标记模仿学习](week10/README.md)　同一物理状态生成教师与学生视图，比较轮廓和学习模型。　[三种视觉方法](week10/pose.mp4)

<a id="week11"></a>

**第 11 周**　[小样本迁移与遗忘](week11/README.md)　增加 SO-101 示范时，同步衡量目标平台改善和原平台退化。　[微调对照](week11/pose.mp4)

<a id="week12"></a>

**第 12 周**　[主动感知与 DAgger](week12/README.md)　从学生访问的状态补采示范，衡量复查收益、耗时和反向修正。　[主动复查视频](week12/pose.mp4)

### 十三到十五周 · 从图文选槽到动作块

<a id="week13"></a>

**第 13 周**　[SmolVLM 双语选槽](week13/README.md)　用同一幅图的多条指令检验目标颜色、否定词和干扰色。　[四种指令回放](week13/actions.mp4)

<a id="week14"></a>

**第 14 周**　[连续位姿与编码器反馈](week14/README.md)　从离散槽号预测局部连续位姿，分析释放前的关节复查。　[连续放置视频](week14/continuous.mp4) · [误差反馈图](week14/feedback.png)

<a id="week15"></a>

**第 15 周**　[MLP、ACT 与 Flow Matching](week15/README.md)　比较 16 个航点的生成速度、落座、平滑度和双路线覆盖。　[网络](chunk_model.py) · [得分](week15/scores.csv) · [端到端计时](week15/joint.csv)

[![SO-101 上三个动作头对同一句指令生成的实际轨迹](week15/example.png)](week15/chunks.mp4)

[路线对比](week15/routes.png) · [速度与平滑度](week15/tradeoff.png) · [按请求检查 2,560 次回放](week15/runs.csv)

### 十六到十九周 · 高层规划与本地反应

<a id="week16"></a>

**第 16 周**　[异步改令与双频控制](week16/README.md)　目标颜色和夹具位置同时变化，分开测语义改派与即时纠偏。　[执行器](dual_live.py) · [得分](week16/scores.csv)

<a id="week17"></a>

**第 17 周**　[三件工单、执行记忆和重规划](week17/README.md)　训练三位记忆和计划生成器，用回执更新下一项。　[在线工单](mission_live.py) · [轨迹](week17/live.csv) · [计数](week17/scores.csv)

<a id="week18"></a>

**第 18 周**　[抓空恢复、动态避障与主动请求](week18/README.md)　本地快层用视觉、关节与技能决定继续或请求上层。　[分场景得分](week18/scores.csv)

**第 19 周**　[GPT-6.3 Astra 与本地 VLA](week19/README.md)　把读图、调度和记忆交给会话，保留执行器和质检规则。　[运行入口](astra_eval.py)

## 目录与复现约定

- 根目录的 `*.py` 是仿真、训练、推理、统计、绘图与测试入口。`scara.xml` 中的导轨占位符由 Python 注入。[源码导览](docs/architecture.md)按调用顺序说明各模块。
- `weekN/` 存放实验快照。`baseline.csv`、`fine.csv`、`quarter.csv` 在根目录。`.venv/` 下的基础模型和外部机器人资产需要按[手册](docs/setup.md)另行准备。
- 测试优先运行单例或读表。许多训练、汇总和视频脚本会覆盖同名文件。比较实验时保留原始快照，记录代码版本、随机种子、依赖和运行硬件。`./ros7.sh test` 在完整环境中执行全套测试。
- 全部物理结论来自 MuJoCo。SO-101 模型带项目专用指端和工位改动。仿真里通过质检、关节检查或碰撞测试，均不能作为实体设备的验收结论。
