# 运行手册 · 从读一行结果到复现整张工单

[首页](../README.md) · [环境选择](#choose) · [基础抓放](#base) · [模型与显卡](#cuda) · [SO-101](#assets) · [ROS 2](#ros) · [第 16–19 周](#orders) · [测试](#verify) · [排错](#trouble)

本文中的命令都从仓库根目录执行，示例使用 Linux 和 Bash。**只复核表格时可直接从下面的标准库示例开始。** 安装依赖、重新推理、推进物理仿真、再训练是四种不同工作。每节都说明了哪些已有文件会被使用、何时会生成新结果。

<a id="choose"></a>

## 先选一条最短的运行路径

| 工作 | 要安装的依赖 | 额外资源 |
| --- | --- | --- |
| 查阅各周结果、用 `csv` 复算计数 | 浏览器或 Python 标准库 | 无需启动仿真 |
| SCARA 基础抓放、步长和夹具、单轴几何控制 | [requirements.txt](../requirements.txt) | 图像模式需要可用的 OpenGL 后端 |
| CNN、PPO、模仿学习、主动感知 | [requirements-cnn.txt](../requirements-cnn.txt)，包含基础依赖 | 本项目的 GPU 训练按 CUDA 环境复现 |
| 实际加载 SmolVLM 与动作头 | [requirements-vla.txt](../requirements-vla.txt)，包含 CNN 依赖 | CUDA、基座权重、对应适配器 |
| SO-101 物理回放与多平台测试 | 先按任务选择上面一项 | 另取固定版本的 MJCF、网格与许可 |
| 第 7、8 周跨进程部署 | CNN 依赖与独立的 [requirements-ros2.txt](../requirements-ros2.txt) | 两个本机 ROS 2 进程。第 8 周还需要 SO-101 |
| 重画中文图和导出视频 | 对应实验所需环境 | Noto Sans CJK 字体，部分视频还需 EGL 渲染 |

| 工单实验 | 额外需要什么 | 最小输出 |
| --- | --- | --- |
| 第 16 周异步改令 | 第 13–15 周的前端、局部模型与动作头，VLA 环境 | 版本变化、目标和每次运动修正 |
| 第 17 周规划 | 本地基座、双语选槽与规划两个适配器、放置权重 | 记忆、计划、动作、回执和是否完成 |
| 第 18 周搬运反应 | 第 17 周环境及 [policy.npz](../week18/policy.npz) | 避障、重抓、请求与改派记录 |
| 第 19 周已有对话回放 | VLA 软件依赖、CUDA、局部动作权重、原工位图和原对话 | 重新执行的工单和逐轮事件，不发起新的模型请求 |
| 第 19 周新图交互 | 回放环境，另需能读图并按协议提供回复的会话 | 新问题、原始回答、动作与评分依据 |
| 第 19 周两个本地对照 | VLA 环境、CUDA、SmolVLM 基座及两个任务适配器 | 同一批工位的本地推理轨迹 |

先检查当前目录里有没有最新结果。若使用较早的检出，`week19` 可能尚未包含在该修订中。下例只读 CSV，可用系统 Python，不会触发下载。

```bash
python3 - <<'PY'
import csv
from pathlib import Path
p = Path("week19/scores.csv")
with p.open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["condition"] == "all":
            print(row["method"], row["orders"], row["complete"], row["correct_stop"])
PY
```

预期 `smol 64 30 8`、`joint 64 30 8`、`astra 64 38 16`。最后两列分别来自 48 单要求完成和 16 单要求停机，不能把两列各自除以 64。若要理解任一决策，先找[工单表](../week19/trials.csv)，再按方法和帧回到[事件](../week19/astra/events.csv)。字段口径见[判分手册](metrics.md)。

<a id="base"></a>

## 1. 建立 Python 环境，先验证物理再验证成像

已有目录时跳过下载和切换目录。已有可用虚拟环境时跳过创建。建议先记录 `git rev-parse HEAD` 和 `git status --short`，判断本地新增实验是否已进入版本历史。仅克隆远端无法带上尚未提交的文件。

```bash
git clone https://github.com/ZedingZhang/mujoco-scara-lab.git
cd mujoco-scara-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import mujoco, numpy; print(mujoco.__version__, numpy.__version__)"
```

仓库快照使用 Ubuntu、Python 3.12、MuJoCo 4.1.0、NumPy 2.3.5。历史设备包含 Intel i5-10600KF 和 RTX 3060 12 GB。基础依赖还包括 Pillow、GLFW 和 imageio-ffmpeg。使用[启动器](../run.sh)时解释器固定为项目下的 `.venv/bin/python`，激活其他环境不会改变这一路径。

直接运行 Python 脚本时可先设置以下环境变量。渲染后端要在导入 MuJoCo 前选择。后两项限制每个工作进程中的数学库线程，多个仿真进程并行时尤其有用。批量例子有时将两项都设为 1。

```bash
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
```

### 第一次对照

```bash
./run.sh --mode fixed --offset 6
./run.sh --mode rgb --offset 6
```

| 默认入口和步长 | 目标误差 | 松爪误差 | 终态中心高度 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 固定坐标 | −6.000 mm | −6.000 mm | 13.464 mm | `unseated` |
| 单帧 RGB | +0.005 mm | +0.005 mm | 5.998 mm | `ok` |

世界 X 正向移动 6 mm 的是夹具。固定目标仍停在原坐标，因此工件相对夹具偏左。RGB 使用已知标记高度和顶视相机内参反投影。目标误差反映初始定位，松爪误差反映持件运输后的实际结果。若固定模式成功运行而 RGB 初始化失败，先查 EGL 能否创建渲染上下文。若 RGB 可以输出图像但报标记缺失，再检查色块与相机。

### 查看桌面回放，或生成自己的视频

```bash
./run.sh --mode fixed --offset 6 --view --once
./run.sh --mode rgb --offset 6 --view --once
./run.sh --offset 6 --flare 4 --video my_demo.mp4
```

前两行需要图形桌面。物理先计算完，再由[回放器](../replay.py)播放。去掉 `--once` 可循环。C 在全景、槽口特写和俯视间切换，空格暂停，R 重播，Esc 退出。全景支持鼠标拖动和滚轮。第三行由[比较程序](../comparison.py)把固定与 RGB 放在同一视频里，含慢放，输出到 `my_demo.mp4`。视频时长与仿真时间不等。重画带中文的字幕和图需要字体，可对照[绘图代码](../plot_study.py)检查 Ubuntu 的 `fonts-noto-cjk` 及字重。

## 2. 只改变一个物理条件

下表是[基础入口](../arm.py)的参数。后面的专题入口各有自己的解析器，使用 `.venv/bin/python 脚本名.py --help` 了解该脚本的可选项。

| 参数 | 默认值 | 作用与限制 |
| --- | --- | --- |
| `--mode` | `rgb` | `fixed` 固定坐标，`rgb` 俯视单帧，`bias` 在 RGB 目标上加标定偏差 |
| `--offset` | 6 | 实际夹具相对名义点的 X 偏移，−10 到 +10 mm，可带小数 |
| `--flare` | 4 | 顶口每侧外扩 0–15 mm 整数，0 表示直壁 |
| `--knee-mm` | 8 | 竖直段与斜面相接的高度，1–17 mm 整数 |
| `--rail-mu`、`--table-mu` | 0.5 | 滑动摩擦参数，各为 0.2–1.5 |
| `--dt-ms` | 1 | 1、0.5、0.25、0.125 ms，改变物理子步数，控制周期仍为 5 ms |
| `--bias-mm` | +3 | 仅单例 `--mode bias`，−9 到 +9 mm，不与 sweep 或 video 合用 |
| `--view`、`--video PATH`、`--sweep PATH` | 都关闭 | 三者互斥，`--once` 只能和 `--view` 一起用 |
| `--sweep` | 指定输出 CSV 才运行 | 固定 3 档入口、3 种定位和 21 个整数偏移，不能另改几何、摩擦和偏差 |

比较步长时保持控制周期和入口不变。下例的释放误差都约为 +3.076 mm，预期 1 ms 卡住，另两档落平。[第 1 周](../week1/README.md)解释了移除夹持后的接触如何改变结果。

```bash
for dt in 1 0.5 0.25; do
    ./run.sh --mode bias --offset -5 --flare 4 --bias-mm 3 --dt-ms "$dt"
done
```

全扫描每次 189 个条件。以下命令使用单独的文件名，匹配 [.gitignore](../.gitignore) 的 `my_*.csv` 规则。请确认同名文件没有其他用途。`study.py` 默认读取根目录 `baseline.csv`、`fine.csv`、`quarter.csv`，不会自动改读这里的新文件。

```bash
./run.sh --sweep my_run.csv
./run.sh --dt-ms 0.5 --sweep my_fine.csv
./run.sh --dt-ms 0.25 --sweep my_quarter.csv
```

如果研究目标是改变几何、摩擦或放料高度，使用[第 2 周的设计扫描](../week2/README.md)。如果要让夹具在搬运中继续移动，使用[第 3 周观测脚本](../week3/README.md)。基础入口对偏移和几何设置有限制，三个实验的控制变量不同。

<a id="cuda"></a>

## 3. 为学习模型准备依赖和缓存

只做 CNN、PPO 或姿态模仿可用第一行。需完整 VLA 依赖时可从第二行开始，它会递归安装 CNN 与基础依赖。随后检查包约束、驱动可见性与 BF16 支持。

```bash
.venv/bin/python -m pip install -r requirements-cnn.txt
.venv/bin/python -m pip install -r requirements-vla.txt
.venv/bin/python -m pip check
.venv/bin/python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print("BF16", torch.cuda.is_bf16_supported())
PY
```

记录使用 PyTorch 2.8.0+cu128、torchvision 0.23.0、Transformers 4.53.3、PEFT 0.16.0。实际安装到哪个 CUDA 构建取决于本机包源。`pip check` 只检查包依赖关系。MuJoCo 的物理积分、EGL 渲染与 Torch 推理是独立环节。物理能运行时仍有可能没有可用的 CUDA。

### 本地基座与四份 LoRA

[加载器](../vla_model.py)需要 CUDA，以 BF16 载入 `HuggingFaceTB/SmolVLM-256M-Instruct`。固定修订是 `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`。默认目录 `.venv/smolvlm` 缺少 `model.safetensors` 时会请求下载。可将 `SMOLVLM_PATH` 指向已有的相同修订目录。若权重文件存在但配置、词表或处理器文件不全，加载器可能直接在本地报错。检查整个目录，避免把另一个版本的配置混入。

| 要执行的任务 | 项目内权重 | 如何接入 |
| --- | --- | --- |
| 单色英文基准 | [adapter](../week13/adapter/README.md) | `vla_eval.py --adapter adapter` |
| 英文双颜色 | [contrast](../week13/contrast/README.md) | `vla_eval.py --adapter contrast` |
| 中英文选槽及后续动作 | [bilingual](../week13/bilingual/README.md) | 选槽端加载到文本解码器 |
| 多步记忆与计划 | [planner](../week17/planner/README.md) | 工单脚本另建规划端，按三位记忆和受限词表解码 |

前三份依次训练，推理时每个模型只挂对应阶段的适配器。工单侧的规划与选槽可各自使用一个模型实例。原始图片、示范、局部 CNN、动作头和适配器的关系见[源码导览](architecture.md)。如只核对第 19 周已有回复，回放入口使用 `Motion`，不调用 SmolVLM 的基座推理，仍需安装它所在模块的导入依赖。

<a id="assets"></a>

## 4. 准备 SO-101，区分三代单例

```bash
.venv/bin/python so101.py
.venv/bin/python planar.py --robot so101 --domain combined --case 6
```

[安装脚本](../so101.py)固定上游修订 `c78175e250ba36b0c131b8886bdce64eb77bb22a`，将 XML、网格和许可放到 `.venv/so101`，校验[摘要清单](../week8/sha256.txt)。正常会打印 `SO-101 checked 6 actuators`。日常仿真只检查缓存。若缺文件或摘要错误，重新运行安装步骤，保留仓库的校验清单。已有缓存可以先做只读核验。

```bash
(cd .venv/so101 && sha256sum -c ../../week8/sha256.txt)
```

装好学习依赖与资产后，依次尝试选槽、三轴连续纠偏、16 个航点的动作块。它们都允许使用已发布权重。

```bash
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
.venv/bin/python continuous_demo.py --inject
.venv/bin/python chunk_live.py --method flow
```

| 入口 | 本例图像与参考答案 | 建议核对的输出 |
| --- | --- | --- |
| [第 13 周](../week13/README.md) | 帧 152，绿色 D | 输出字母，另看所选槽的物理结果 |
| [第 14 周](../week14/README.md) | 默认帧 416，绿色 D | 连续位姿、注入偏差与编码器修正 |
| [第 15 周](../week15/README.md) | 默认帧 459，蓝色 D | 16 个航点、放置误差与平滑度 |

`Selected fixture only` 只表示模型选中的槽在物理上是否落座。更改文字时，先查对应的[第 13 周标签](../week13/labels.csv)或[第 14 周标签](../week14/labels.csv)，0–3 对应 A–D。支持 `--expected` 的入口使用它评分，改文字不会同步改评分目标。第 19 周编号属于另一个图像库。

<a id="ros"></a>

## 5. 可选的 ROS 2 通信与关节审计

第 7、8 周按如下方式装 Jazzy 的 Python 依赖。保持 CNN 环境已就绪，将 ROS wheels 放在 `.venv/ros7`。最后一行还需 SO-101 资产。后续单机工单不依赖这两个 ROS 节点。

```bash
.venv/bin/python -m pip install uv
.venv/bin/uv pip install --python .venv/bin/python --target .venv/ros7 -r requirements-ros2.txt
./ros7.sh --case 14 --domain lag260
./ros7.sh transfer --case 30
```

[ROS 启动器](../ros7.sh)追加 Python、动态库与 AMENT 路径，选择 `rmw_fastrtps_cpp`，仅本机发现，默认域 87。单条命令会管理策略进程生命周期。要分开观察，先在一个终端运行 `./ros7.sh policy`，在同一域的另一个终端运行 `./ros7.sh client --case 14 --domain lag260`。结束后关闭手动启动的策略进程。并发实验请分配不同 `ROS_DOMAIN_ID`。

[通信实验](../week7/README.md)用图像与接触话题发请求并等待匹配回复。[关节审计](../week8/README.md)另记目标角与编码器模拟值。`./ros7.sh dryrun` 会更新审计文件。本机消息延迟与仿真内的注入延迟要分别解释。

<a id="orders"></a>

## 6. 从中途改令到整单回放

以下示例从第 16 周的在线控制开始。`mktemp -d` 创建一个新的父目录，输出写入独立子目录。运行完可从终端打印的路径找回日志。第 16 周入口执行多条运动，若只需一个工单可以直接从第 17 周两行开始。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
echo "$out"
.venv/bin/python dual_live.py --out "$out/dual"
.venv/bin/python mission_live.py --fault busy
.venv/bin/python mission_live.py --policy strict --fault busy
.venv/bin/python reflex_live.py --scene wall
.venv/bin/python reflex_live.py --scene persistent
```

- [第 16 周](../week16/README.md)检查颜色版本变化与局部位置更新是否分别生效。
- [第 17 周](../week17/README.md)用相同占用脚本比较灵活顺序和严格顺序。前者可先完成另一项，后者按计划等待。
- [第 18 周](../week18/README.md)看封路时能否主动请求上层，以及反复抓空后能否停机。只读最终完成标志会把预期停机与执行失败混为一类。

### 用保存的 Astra 回答重跑一次带计时的物理工单

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
.venv/bin/python astra_eval.py replay --source week19/timed --transcript week19/timed/astra --timed --out "$out/one"
cat "$out/one/orders.csv"
cmp week19/timed/astra/orders.csv "$out/one/orders.csv"
cmp week19/timed/astra/events.csv "$out/one/events.csv"
```

预期任务顺序 `blue green red`，实际完成顺序 `blue red green`，状态 `complete`，两次 `cmp` 成功时没有输出。`--source` 给出设计与图片，`--transcript` 指向含原始轮次的目录，`--out` 必须是尚未存在的子目录。`--timed` 仅供单条交互或其回放。批量比较统一采用 200 ms 的仿真保持，若手动传 `--hold-ms` 则要求非负且为 5 ms 的整数倍。

### 复算 64 单，或拿新工位读图

```bash
out=$(mktemp -d)
.venv/bin/python astra_eval.py replay --transcript week19/astra --out "$out/replay"
cmp week19/astra/orders.csv "$out/replay/orders.csv"
cmp week19/astra/events.csv "$out/replay/events.csv"
.venv/bin/python astra_report.py --source week19 --out "$out/report" --matched
cmp week19/scores.csv "$out/report/scores.csv"
```

最后两行从 `week19` 的三套已存结果重算报告，独立于上面的新回放。若需复核新生成的物理结果，请使用[从种子重建三组对照](../week19/README.md#rebuild)的步骤，将 `--source` 指向新的批次根目录。批量回放不产生新的 Astra 判断。要重新生成任务并让会话读图，请按[交互流程](../week19/README.md#interactive)运行 `prepare` 和 `session`。后者会等待标准输入。仓库没有内置 GPT 服务。`smol`、`joint` 是两种本地推理对照，不能用已有对话代替它们的新推理结果。

<a id="verify"></a>

## 7. 分层验证，保留可比较的原始快照

```bash
MUJOCO_GL=egl .venv/bin/python -m unittest -v test_arm test_study test_design
.venv/bin/python -m unittest -v test_chunk
./ros7.sh test
```

第一行只覆盖基础控制、接触和资产。第二行依赖动作块产物与平台缓存。第三行在完整环境执行全仓测试，启用 ROS 相关用例，默认测试域 88，冲突时使用 `SCARA_TEST_DOMAIN` 调整。直接运行 `.venv/bin/python -m unittest -v` 时，部分用例会按依赖和环境变量跳过。请同时记录通过、失败与跳过数。

只查最新协议时，可先用下面两个较小的测试组。它们检查各自依赖的已存数据和规则，不能替代用新图生成新回答。

```bash
.venv/bin/python -m unittest -v test_mission test_reflex
.venv/bin/python -m unittest -v test_astra
```

**要保留自己的实验分支时**，优先选支持 `--out` 的脚本并使用新目录。较早的训练、评测和绘图入口常写死 `weekN` 路径。先对含未提交文件的当前目录做独立备份，再在副本中执行覆盖式步骤。只重新训练一个上游网络时，旧特征、选择结果、动作轨迹和报告仍可能留在磁盘上。按[依赖说明](architecture.md)从受影响的第一层开始重建。

<a id="trouble"></a>

## 8. 从第一处异常开始排错

| 现象 | 最小检查 | 应对 |
| --- | --- | --- |
| 启动器找不到 Python | `.venv/bin/python --version` | 先确认仓库根目录和 Python 3.12 环境，安装依赖时也用这个解释器 |
| 固定模式可运行，RGB 初始化失败 | 比较两条基础单例 | 检查 EGL 驱动和渲染后端，在导入 MuJoCo 前设定环境。无桌面不要加 `--view` |
| 看不到绿色标记 | 用未修改的默认镜头跑 RGB | 检查颜色、遮挡、像素数量和相机。基础定位需要至少 15 个绿色像素 |
| 有 GPU 但 VLA 拒绝启动 | 查看 `torch.version.cuda` 和可用性 | 对照解释器、驱动与已安装的 Torch 构建。物理或绘图成功无法说明 CUDA 可用 |
| 找不到 SO-101 网格 | 运行 `so101.py` 和校验命令 | 核对缓存路径与下载，避免临时改用另一版本的 XML |
| 图片中文显示失败 | 查看 `/usr/share/fonts/opentype/noto` | 检查字体包及 Regular、Bold 两个字重 |
| 资源不足、多个 worker 同时失败 | 单例通过后降到 `--jobs 1` | 仅对支持 `--jobs` 的批量入口使用，先限制 CPU 数学库线程 |
| ROS 发现超时 | 确认两端域、依赖路径和旧进程 | 先用单脚本启动，不要在同一域同时启动两对策略服务 |
| 结果与发布表不同 | 检查阶段、种子、权重、域、单位、分母 | 先定位首个不同的回合，区分图像、预测、动作、物理结果和主机计时 |

| 工单问题 | 优先检查 | 恢复方式 |
| --- | --- | --- |
| 输出目录已经存在 | 第 19 周的 `--out` 是否直接用了已创建的父目录 | 传入该目录下面未创建的子目录，保留之前的回答 |
| 交互窗口停在一轮请求 | 当前模式是否为 `session` | 新任务需按图和回执提供回答，复核旧任务改用 `replay` |
| 回放轮数、编号或输入不匹配 | 工位设计、图像、对话目录与计时选项是否来自同一批 | 计时单用 `week19/timed`，批量用 `week19`，不要交叉混用 |
| 选对字母却判整单失败 | 对照各轮 `feedback`、`within`、记忆和实际完成顺序 | 分别检查错槽、质检退回、恢复预算和终止原因 |
| 事件相同但耗时不同 | 核对计时范围、GPU 同步、设备、线程和预热 | 性能对照保留原始计时与环境，同一批次比较 |

以上过程只启动仿真和本地进程。工位改装、接触阈值与关节轨迹未经过实体硬件验证。
