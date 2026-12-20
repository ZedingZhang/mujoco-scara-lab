# 从第一次抓放到完整复现

[项目首页](../README.md) · [模块依赖](architecture.md) · [判分规则](metrics.md) · [数据字典](data.md)

所有命令都从仓库根目录运行。阅读结果、查看视频、重新执行一个工况、重新训练模型分别需要不同环境。**如果只想确认模型能否运行，先选带 `--case`、`--frame` 的单例或明确标注的演示命令。** 批量脚本一般直接覆盖仓库中的发布结果。

## 选择需要的环境

| 工作 | 要安装的依赖 | 额外资源 |
| --- | --- | --- |
| 查阅各周结果、用 `csv` 复算计数 | 浏览器或 Python 标准库 | 无需启动仿真 |
| SCARA 基础抓放、步长和夹具、单轴几何控制 | [requirements.txt](../requirements.txt) | 图像模式需要可用的 OpenGL 后端 |
| CNN、PPO、模仿学习、主动感知 | [requirements-cnn.txt](../requirements-cnn.txt)，包含基础依赖 | 本项目的 GPU 训练按 CUDA 环境复现 |
| 实际加载 SmolVLM 与动作头 | [requirements-vla.txt](../requirements-vla.txt)，包含 CNN 依赖 | CUDA、基座权重、对应适配器 |
| SO-101 物理回放与多平台测试 | 先按任务选择上面一项 | 另取固定版本的 MJCF、网格与许可 |
| 第 7、8 周跨进程部署 | CNN 依赖与独立的 [requirements-ros2.txt](../requirements-ros2.txt) | 两个本机 ROS 2 进程。第 8 周还需要 SO-101 |
| 重画中文图和导出视频 | 对应实验所需环境 | Noto Sans CJK 字体，部分视频还需 EGL 渲染 |

发布环境为 Ubuntu、Python 3.12、MuJoCo 4.1.0。已有记录使用 Intel i5-10600KF、RTX 3060 12 GB，训练环境 PyTorch 2.8.0+cu128。依赖文件固定 Python 包版本，实际 CUDA 构建、驱动和显卡请在本机核对。物理积分在 CPU 上进行，EGL 渲染和训练是两条不同的 GPU 使用路径。

<a id="base"></a>

## 1. 建立基础环境

首次下载仓库执行前两行。已有本地检出时直接进入仓库。已有可用 `.venv` 时省略创建步骤。

```bash
git clone https://github.com/ZedingZhang/mujoco-scara-lab.git
cd mujoco-scara-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import mujoco, numpy; print(mujoco.__version__, numpy.__version__)"
```

[run.sh](../run.sh) 固定使用仓库的 `.venv/bin/python`，默认 `MUJOCO_GL=egl`。从 Python 直接调用评测时可先在当前终端设定下列变量。后两项限制每个工作进程内的数学库线程，防止大量并行进程争抢 CPU。

```bash
export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
```

### 第一个能区分两种策略的对照

```bash
./run.sh --mode fixed --offset 6
./run.sh --mode rgb --offset 6
```

| 默认入口和步长 | 目标误差 | 松爪误差 | 终态中心高度 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 固定坐标 | −6.000 mm | −6.000 mm | 13.464 mm | `unseated` |
| 单帧 RGB | +0.005 mm | +0.005 mm | 5.998 mm | `ok` |

夹具向世界 +X 移动 6 mm，固定目标不动，所以工件相对槽的误差为负。先看分类是否符合预期，再比较数值。不同渲染器与浮点实现可能出现细微差别。若两次都偏向同一方向，先查目标估计，再查夹具运动和抓取是否符合预期。

### 桌面查看和无窗口导出

```bash
./run.sh --mode fixed --offset 6 --view --once
./run.sh --mode rgb --offset 6 --view --once
./run.sh --offset 6 --flare 4 --video my_demo.mp4
```

前两条需要图形桌面。程序先跑完物理步骤，再播放记录。去掉 `--once` 循环回放。C 切换全景、槽口特写和俯视图，空格暂停，R 重播，Esc 退出。全景下左键拖动和滚轮控制视角。视角操作不会改变已计算轨迹。视频命令对比 fixed 与 rgb，包含慢放，播放时长不等于仿真周期。图表和字幕使用 Ubuntu 的 `fonts-noto-cjk`，可查 [plot_study.py](../plot_study.py) 中的字体目录。

## 2. 基础程序的参数与组合

[arm.py](../arm.py) 的选项只适用于根目录的基础单轴实验，不能作为其他评测脚本的通用配置。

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

只改变步长再试一次。默认 A 结构，松爪前约偏右 3.076 mm，1 ms 下卡住，另两档落平。详见[接触事件分解](../week1/README.md)。

```bash
for dt in 1 0.5 0.25; do
    ./run.sh --mode bias --offset -5 --flare 4 --bias-mm 3 --dt-ms "$dt"
done
```

完整扫描用自己的输出名，与发布快照分开。下列文件名匹配仓库 `.gitignore`。`study.py` 默认读取根目录三张发布表，不会自动改读 `my_*.csv`。

```bash
./run.sh --sweep my_run.csv
./run.sh --dt-ms 0.5 --sweep my_fine.csv
./run.sh --dt-ms 0.25 --sweep my_quarter.csv
```

<a id="cuda"></a>

## 3. 安装学习模型与核对 CUDA

只做 CNN 或 PPO 可使用第一条。需要全部模型时直接使用第二条。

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

CUDA 可用性与 EGL 可用性分别检查。第十三周的 [vla_model.load](../vla_model.py) 需要 CUDA，底座使用 BF16。首次读取会把固定修订版 `d039ab0d4b9311b617e8ffec1d06c8464364aeb3` 下载到 `.venv/smolvlm`。可把 `SMOLVLM_PATH` 设为已有的同版本完整模型目录。仅有适配器文件无法替代基座。已有 `model.safetensors` 时加载器会直接尝试本地目录，还需要处理器、词表和模型配置。

<a id="assets"></a>

## 4. 准备 SO-101 并跑一次 VLA

```bash
.venv/bin/python so101.py
.venv/bin/python planar.py --robot so101 --domain combined --case 6
```

[so101.py](../so101.py) 从固定提交获取资源，检查 [week8/sha256.txt](../week8/sha256.txt) 中的每一项。成功时打印 `SO-101 checked 6 actuators`。正常仿真加载只检查资源，不自动重新下载。缺失或校验不符时重跑第一条，保留原校验清单。只读验证已有缓存可从仓库根目录执行下列命令。

```bash
(cd .venv/so101 && sha256sum -c ../../week8/sha256.txt)
```

VLA 三个阶段的输入语义不同。下列第一个输出离散选项，第二个打印位姿与关节复查，第三个打印 16 个航点。无需重训。完整适配器说明见[模型卡](../week13/bilingual/README.md)。

```bash
.venv/bin/python vla_eval.py --adapter bilingual --frame 152 --instruction "把零件送到绿色位置。"
.venv/bin/python continuous_demo.py --inject
.venv/bin/python chunk_live.py --method flow
```

第 13 周和第 14–15 周不是同一个图像库。第 13 周第 152 帧绿色为 D。第 14 周默认第 416 帧绿色为 D。第 15 周默认第 459 帧蓝色为 D。改指令时在 [week14/labels.csv](../week14/labels.csv) 核对目标索引，0–3 对应 A–D。`--expected` 只给评分端，未随文字自动更新。

<a id="ros"></a>

## 5. 可选的 ROS 2 分支

从已安装 CNN 依赖的环境开始。把 Jazzy 的 Python wheels 放入独立目标目录，避免把 ROS 依赖装进主环境。脚本读取该目录设置路径和中间件。

```bash
.venv/bin/python -m pip install uv
.venv/bin/uv pip install --python .venv/bin/python --target .venv/ros7 -r requirements-ros2.txt
./ros7.sh --case 14 --domain lag260
./ros7.sh transfer --case 30
```

最后一行还需要 SO-101。以 [ros7.sh](../ros7.sh) 启动，`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`。默认本机发现、域 87。若手动拆进程，先开 `./ros7.sh policy`，另一个终端用 `./ros7.sh client --case 14 --domain lag260`。两个终端应使用相同 ROS 域，结束时关闭手动启动的策略进程。多个实验使用不同域。[协议细节](../week7/README.md)和[关节接口](../week8/README.md)分别记录策略消息与观测消息。

## 6. 验证和复现的层次

```bash
MUJOCO_GL=egl .venv/bin/python -m unittest -v test_arm test_study test_design
.venv/bin/python -m unittest -v test_chunk
./ros7.sh test
```

- 第一条覆盖基础机械臂、步长与资产。第二条需要第十五周产物和 SO-101 缓存。第三条从完整环境运行全仓测试，默认测试域 88，可用 `SCARA_TEST_DOMAIN` 调整。
- 直接执行 `.venv/bin/python -m unittest -v` 与 ROS 启动器设置的测试环境不同。阅读末尾的跳过数与原因，有些用例按 Torch、模型、ROS 环境选择执行。
- 只读验证优先用单例和已保存的评测表。重建所有结果前先记录 `git rev-parse HEAD` 和 `git status --short`。脚本常用固定目录，建议在单独的本地克隆中进行覆盖式训练。结束后检查 `git diff --stat`。
- 如果只关心一个阶段，从该周页面的单例开始。上游数据与权重已随仓库发布。重训上游后，应重新生成相应缓存并运行下游评分，避免把新权重配旧动作。

## 7. 排错顺序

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

本仓库只面向仿真。关节审计记录、接触阈值和动作块没有经过实体硬件验证。
