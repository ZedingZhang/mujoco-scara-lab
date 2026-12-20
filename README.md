# MuJoCo SCARA Lab · 机械臂精密上料实验

工件宽 30 mm，槽底宽 32 mm。夹具横移 6 mm 后，机械臂能否把工件放进槽里？这个实验用四轴 SCARA 和平行夹爪比较固定坐标、单帧视觉定位与带标定偏差的视觉定位，并测量导向口几何和仿真步长对落座结果的影响。

[![夹具横移 6 mm 后，固定坐标放料时工件卡住，俯视相机定位后工件落座](preview.png)](demo.mp4)

[8.6 秒对照视频](demo.mp4) · [运动和评测](arm.py) · [机械臂模型](scara.xml) · [回归测试](test_arm.py)

## 快速开始

在 Ubuntu 上使用 Python 3.12 和支持 EGL 的显卡驱动。执行以下命令安装依赖并运行一次无窗口实验。

```bash
git clone https://github.com/ZedingZhang/mujoco-scara-lab.git
cd mujoco-scara-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh --mode rgb --offset 6
```

默认场景应输出 `outcome` 为 `ok`。在桌面环境中运行 `./run.sh --view` 可打开三维窗口。

窗口模式下会先计算一次完整的物理仿真，再循环回放关节和物体位姿。按 C 切换全景、槽口特写和俯视图，空格暂停，R 重播，Esc 退出。全景下可用鼠标左键旋转和滚轮缩放。窗口只控制视角与回放。改实验参数后重新运行。

### 第一轮，比较是否使用相机

```bash
./run.sh --mode fixed --offset 6 --view --once
./run.sh --mode rgb   --offset 6 --view --once
```

默认单侧入口外扩 4 mm，物理步长 1 ms。第一条应输出 `unseated`，第二条应输出 `ok`。去掉 `--view --once` 就只看数据，无须桌面窗口。

### 第二轮，只改一个变量

```bash
for dt in 1 0.5 0.25; do
    echo "dt = $dt ms"
    ./run.sh --mode bias --offset -5 --flare 4 --bias-mm 3 --dt-ms "$dt"
done
```

观察 `release_error_mm` 与 `final_z_mm`。三次释放时都偏右约 3.076 mm，工件最终中心高度依次约为 9.888、5.998、5.998 mm。比较相同条件下的落座和卡住，再把 `--bias-mm` 换成 -3。正负偏差是否对称？先写下预测，再看结果。

| 参数 | 单位和含义 |
| --- | --- |
| `--offset` | 夹具实际 X 偏移，整数 −10 至 +10 mm |
| `--flare` | 槽口顶部每侧向外增加的宽度，0、4 或 8 mm。底部净宽恒为 32 mm |
| `--mode` | fixed 使用名义坐标，rgb 用一帧俯视图估计 X，bias 在估计值上叠加标定误差 |
| `--bias-mm` | 仅供单次 bias 实验，允许 −9 至 +9 mm 的小数，默认 +3 |
| `--dt-ms` | 物理积分步长，1、0.5 或 0.25 ms。控制周期固定为 5 ms |

### 第三轮，跑完整对照

```bash
./run.sh --sweep my_run.csv
./run.sh --dt-ms 0.5 --sweep my_fine.csv
./run.sh --dt-ms 0.25 --sweep my_quarter.csv
./run.sh --offset 6 --flare 4 --video my_demo.mp4
MUJOCO_GL=egl .venv/bin/python -m unittest -v
```

每次 sweep 跑 3 种入口 × 3 种定位 × 21 个整数偏移，bias 固定 +3 mm。视频固定比较 fixed 和 rgb，释放阶段使用慢放。保存时会覆盖同名文件。测试覆盖逆解与关节范围、夹指接触与禁用碰撞后的抓取失败、相机误差与遮挡标记后的报错。

## 实验结果

每格是 21 个偏移中成功落座的个数，顺序是 [1 ms](baseline.csv) / [0.5 ms](fine.csv) / [0.25 ms](quarter.csv)。在 i5-10600KF 与 RTX 3060 上，每轮耗时约 15、24、42 秒。

| 单侧外扩 | 固定坐标 | 单帧 RGB | 单帧 RGB 加 3 mm 偏差 |
| --- | --- | --- | --- |
| 0 mm | 3 / 3 / 3 | 21 / 21 / 21 | 0 / 0 / 0 |
| 4 mm | 7 / 7 / 11 | 21 / 21 / 21 | 20 / 21 / 21 |
| 8 mm | 5 / 5 / 5 | 21 / 21 / 21 | 0 / 0 / 0 |

三种步长共执行 567 次，覆盖同一组 189 个确定性工况。184 组判定在三个步长下一致。另 5 组都在 4 mm 导向口，其中 4 组来自固定坐标、夹具偏移 ±4 和 ±5 mm，第 5 组就是第二轮的例子。**入口加宽并不保证改善落座。** 入口高度保持不变时，外扩量也改变了斜面角度。要区分摩擦、反弹和几何卡滞，需要接触记录与更多对照。当前数据不能证明某一设计在真机上最优，也不能当成独立随机试验估计成功概率。

### 仿真在做什么

- 机械臂用两个旋转关节、一个升降关节和腕部旋转关节定位，手爪另有两根滑动夹指。解析逆解、五次多项式插值、关节位置伺服。夹指靠接触与摩擦搬运 30 × 20 × 12 mm、20 g 的自由刚体。没有绑定工件。夹具网格由 `build()` 注入 XML，直接读模板会缺导轨。
- 取料点固定。相机在动作前用一张 640 × 480 的图像定位绿色标记，根据已知相机参数换算横向坐标。控制只修正 X，轨迹执行期间不再看图。真实夹具位置用于布置场景和打分。这里没有训练模型，也没有实现连续视觉伺服。
- `miss` 表示 2.40 s 时未通过抬升检查，`slip` 表示 4.75 s 时未通过搬运检查，`unseated` 表示最后 1 秒未持续满足落座条件。后者要求工件投影在槽内、中心高度距 6 mm 小于 0.3 mm、倾斜不超过约 2°，并满足线速度及角速度阈值。全部通过才记 `ok`。这些是判定阶段，不能仅由标签推断具体物理原因。
- `aim_error_mm` 是规划目标与真实槽中心的横向差，`release_error_mm` 是开始松爪前工件中心与槽中心的横向差，正值朝 +X。两列同号且接近时，先检查感知和标定。若两者相差很大，再检查抓取与轨迹跟踪。

### 环境与边界

已在 Ubuntu、Python 3.12、MuJoCo 4.1.0 下测试。物理计算在 CPU 上，NVIDIA EGL 用于离屏渲染。交互窗口需要桌面显示。导出带中文字幕的视频还需要 Ubuntu 的 `fonts-noto-cjk` 字体包。

机械臂外壳碰撞、驱动器限力和传感器噪声等均做了简化。接触参数没有实测辨识。此程序仅供仿真，轨迹与控制参数不得直接下发真机。下一步可先读 [MuJoCo Python 接口](https://mujoco.readthedocs.io/en/stable/python.html)，在 `trial()` 中记录逐控制周期的接触事件。
