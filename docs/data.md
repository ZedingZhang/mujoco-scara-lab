# 数据字典 · 文件清单、关联键与复核示例

[首页](../README.md) · [运行与依赖](setup.md) · [判分与分母](metrics.md) · [源码与数据流](architecture.md)

本页按仓库快照列出 **187 份 CSV、61 个 NumPy 归档、4 份 LoRA 权重、23 份 JSON 和 2 份逐轮对话**。每周先说明怎样定位一次试验，再列出文件用途、实际行数、原始表头与关联资源。数据行不含表头。复跑后权重、计时与累计行数可能变化。

<a id="directory"></a>

- [第 1 周](#w1) · [第 2 周](#w2) · [第 3 周](#w3) · [第 4 周](#w4) · [第 5 周](#w5)
- [第 6 周](#w6) · [第 7 周](#w7) · [第 8 周](#w8) · [第 9 周](#w9) · [第 10 周](#w10)
- [第 11 周](#w11) · [第 12 周](#w12) · [第 13 周](#w13) · [第 14 周](#w14) · [第 15 周](#w15)
- [第 16 周](#w16) · [第 17 周](#w17) · [第 18 周](#w18) · [第 19 周](#w19)

## 读表前先固定三个条件

1. **确认实验批次。** 同名 `runs.csv` 在不同周代表不同对象。`test_`、`heldout_`、`recovery/`、`timed/` 都有自己的设计和编号。用完整路径保存来源，勿只用文件名。
2. **确认一行代表的对象。** 工况、回合、观测、动作、控制周期与分组汇总分别计数。一张工单连接多行事件后，直接数行会把一张工单算多次。先按实体键归并，再按方法和条件汇总。
3. **确认要比较的目标。** `target`、`slot`、`action`、`choice` 的角色会随阶段变化。第 15 周 `slot` 是任务标签，第 19 周事件的 `slot` 是实际选择。工件在错误槽内落稳时，物理上可能成功，指令仍未完成。

### 通用字段与容易误解析的值

| 常见写法 | 使用方式 | 典型误读 |
| --- | --- | --- |
| `case, scene, frame, seed` | 分别可能标记脚本、场景、图像、随机流。每周下方给出具体对应 | 有些阶段的 `scene` 是类别字符串。不同周的同号图像无全局对应 |
| `robot, method, policy, mode` | 标记平台、比较方法、顺序规则或消融开关。比较两策略时先按完整键检查每组是否唯一 | 缺少平台、任务约束或种子会将多种实验挤成一行 |
| `split, suite, domain, condition` | 训练与测试划分、脚本集合、扰动或汇总范围 | `all` 已包含各子组。不要用分组结果和合计一起求和 |
| `stage, check, step, k` | 观测阶段、检查轮次、派工步号或运动相位 | 不同表从 0、1 或 −1 开始。暂停时运动索引还能重复 |
| `*_mm, *_deg, *_rad_s, *_N, *_px` | 毫米、度、弧度每秒、牛顿、像素 | `qpos` 和关节审计量使用各自模型单位。图像平移不能直接当末端位移 |
| `*_s, *_ms, p50, p95, mean, median` | 秒、毫秒、分位数、均值与中位数 | 同一文件可能同时有仿真时间和实际推理时间。比例与百分比按表头和生成程序核对 |
| 空白、`0`、`False` | `csv.DictReader` 都读为字符串。先检查空白，再按数值或明确的布尔枚举解析 | `bool("0")` 和 `bool("False")` 都为真。空白常为未测、未松爪或当前行不适用 |

CSV 使用 UTF-8 和标准 CSV 引号，英文双颜色指令常含逗号。用 `csv.DictReader` 保留字段名，避免按字符逗号拆分。表头按原文件次序列出。数组尺寸按 NumPy 顺序书写，图像通常是样本、高、宽、RGB 通道，动作序列是样本、时间、坐标。`np.load(..., allow_pickle=False)` 能列出键和维度。归档的数组元素总数可能包含常量、归一化统计、运行均值，不能直接当作可训练参数量。

## 四个可以直接运行的只读核查

从仓库根目录运行。前两段只需要 Python 标准库，第三段需要 NumPy，最后一段需要 Pillow。

### 用第 13 周的动作连接实际物理分支

```python
import csv
with open("week13/physics.csv", encoding="utf-8") as f:
    physical = {(r["robot"], r["scene"], r["action"]): r for r in csv.DictReader(f)}
with open("week13/bilingual.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if (r["model"], r["frame"], r["kind"], r["target"]) != ("bilingual", "152", "zh_first", "3"):
            continue
        p = physical[r["robot"], r["scene"], r["action"]]
        print(r["instruction"], r["scene"], r["target"], r["action"],
              r["correct"], p["seated"], r["success"])
```

这条请求的物理场景号是 104。目标 D，实际动作 C。预测不正确，所选槽落座，整条指令失败，最后三个数依次为 0、1、0。按目标位置去查物理分支会误把另一次动作的结果写进这次请求。

### 从第 19 周的单号展开计划和实际结果

```python
import csv
from pathlib import Path
base = Path("week19/astra")
with (base / "orders.csv").open(encoding="utf-8") as f:
    order = next(r for r in csv.DictReader(f) if int(r["frame"]) == 2)
with (base / "events.csv").open(encoding="utf-8") as f:
    steps = [r for r in csv.DictReader(f) if r["frame"] == order["frame"]]
print(order["order"], "->", order["completed"], order["status"])
for r in sorted(steps, key=lambda x: int(x["step"])):
    print(*(r[k] for k in ("step", "job", "event", "memory", "plan",
                          "action", "transfer", "feedback", "shifted", "xy_mm")))
```

输出应能看出封路后改序、绿色退回再试、最后结束。某轮的 `job, event` 对应上次结果。`action, feedback` 才是本轮采取的动作和产生的反馈。第一轮与结束轮有空列是正常现象。

### 从动作块的 CSV 行号取回计划与实测轨迹

```python
import csv
import numpy as np
with open("week15/runs.csv", encoding="utf-8") as f:
    row = next(r for r in csv.DictReader(f)
               if (r["method"], r["frame"], r["slot"]) == ("flow", "473", "1"))
i = int(row["id"])
with np.load("week15/plans.npz", allow_pickle=False) as plans:
    path = plans["path"][i]
with np.load("week15/tracks.npz", allow_pickle=False) as tracks:
    measured = tracks["xy_mm"][i]
print(i, path.shape, measured.shape, row["choice"], row["outcome"])
print("last waypoint", path[-1], "release", row["xy_mm"], row["yaw_deg"])
```

计划是 `(16, 3)`，实测为 `(17, 2)`。实测第 0 行是搬运起点，若对齐相位，应取 `measured[1:]` 对应 16 个航点，先检查坐标系与量纲。末航点是指令，松爪误差还受下降和伺服影响。

### 校验工位图与对话引用

```python
import hashlib
import json
from pathlib import Path
from PIL import Image
for root in (Path("week19"), Path("week19/timed")):
    cases = json.loads((root / "design.json").read_text(encoding="utf-8"))["cases"]
    records = [json.loads(line) for line in
               (root / "astra/transcript.jsonl").read_text(encoding="utf-8").splitlines()]
    for i, case in enumerate(cases):
        with Image.open(root / "rgb" / f"{i:02d}.png") as image:
            assert image.size == (320, 320)
            assert hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() == case["sha256"]
    packets = [p for record in records for p in record["requests"]]
    assert all(cases[int(p["id"])]["sha256"] == p["sha256"] for p in packets)
    print(root, len(cases), len(records), len(packets))
```

批量目录包含 64 张板、6 轮交互、302 个工单请求。独立计时目录有 1 张板、5 轮交互、5 个请求。该检查只验证图像内容与编号的对应关系。要验证动作、事件和质检，请按[回放步骤](setup.md#orders)从保存的回答重新推进物理。

<a id="w1"></a>

## 第 1 周 · 接触步长与结果翻转

[本周报告](../week1/README.md) · [回到索引](#directory)

比较三个积分步长时，按 `flare_mm, mode, offset_mm` 为相同控制条件配对。根目录三张基准表各自仅含一个积分步长。合并后要保留 `dt_ms`，专题表再用 `release_z_cmd_mm` 区分腕部高度。工件中心高度另在 `final_z_mm` 中。

沿 `events` 的一行回查 `traces` 时，用 `mode, offset_mm, flare_mm, dt_ms`，按 `ms` 排序。相对零点是开始松爪的指令时刻。`below_8_ms` 空白表示前 350 ms 内没有观测到高端越过转折点。`end_*_N` 记录末步各对象的法向力大小之和。读取 `branches` 要再加分叉时间、后续步长和摩擦。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [baseline.csv（根目录）](../baseline.csv) | 189 | 1 ms 基准回合 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [fine.csv（根目录）](../fine.csv) | 189 | 0.5 ms 基准回合 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [quarter.csv（根目录）](../quarter.csv) | 189 | 0.25 ms 基准回合 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [branches.csv](../week1/branches.csv) | 150 | 同一状态改变参数后的终态 | `mode` `offset_mm` `flare_mm` `dt_ms` `fork_ms` `new_dt_ms` `mu` `original` `outcome` `final_z_mm` `final_angle_deg` `end_pads_N` `end_east_N` `end_west_N` `end_table_N` |
| [events.csv](../week1/events.csv) | 15 | 一次翻转工况复跑的关键时刻 | `mode` `offset_mm` `flare_mm` `dt_ms` `release_error_mm` `pads_off_ms` `first_rail_ms` `first_table_ms` `last_rail_before_350_ms` `edge_at_last_load_mm` `below_8_ms` `peak_abs_angle_deg` `outcome` `final_z_mm` `final_angle_deg` `end_pads_N` `end_east_N` `end_west_N` `end_table_N` |
| [runs.csv](../week1/runs.csv) | 55 | 边界条件、放料高度和步长组合 | `mode` `offset_mm` `flare_mm` `dt_ms` `release_z_cmd_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [traces.csv](../week1/traces.csv) | 12,250 | 松爪后一个积分步的运动与载荷 | `mode` `offset_mm` `flare_mm` `dt_ms` `ms` `x_mm` `z_mm` `high_edge_mm` `angle_deg` `vx_mm_s` `vz_mm_s` `omega_y_rad_s` `pads_N` `east_N` `west_N` `table_N` |

### 图像、视频与几何文件

- [preview.png（根目录）](../preview.png)　189,532 字节
- [demo.mp4（根目录）](../demo.mp4)　822,095 字节
- [branches.png](../week1/branches.png)　244,514 字节
- [contact.png](../week1/contact.png)　201,743 字节

<a id="w2"></a>

## 第 2 周 · 夹具设计与资产校验

[本周报告](../week2/README.md) · [回到索引](#directory)

F 和 H 分别写作 `flare_mm`、`knee_mm`。`screen` 每种几何有 63 次运行，`ranking` 每种几何只保留一行。`worst_ok` 是三档导轨摩擦中最少的成功数。读取留出表时固定 `rail_mu, table_mu, dt_ms, release_z_mm, offset_mm`，再比较 F/H。

`assets` 记录编译后实测参数，同一几何在不同摩擦和步长下可能有多行。`faults` 是主动破坏后的检查结果。两份 STL 都按 mm 导入。`diagnostic` 保存反例的最后姿态和支撑力，角度与角速度使用不同单位。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [assets.csv](../week2/assets.csv) | 131 | 一组参数的编译后核验 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `status` `table` `pad_l` `pad_r` `east` `west` |
| [diagnostic.csv](../week2/diagnostic.csv) | 6 | 高摩擦卡滞与单独降低摩擦的对照 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` `x_mm` `z_mm` `high_edge_mm` `angle_deg` `vx_mm_s` `vz_mm_s` `omega_y_rad_s` `pads_N` `east_N` `west_N` `table_N` |
| [faults.csv](../week2/faults.csv) | 8 | 注入的错误和检出结果 | `injected` `detected` |
| [friction.csv](../week2/friction.csv) | 360 | 两处独立摩擦的交叉试验 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [ranking.csv](../week2/ranking.csv) | 37 | 几何的最差组与合计分 | `flare_mm` `knee_mm` `ok_mu_0.3` `ok_mu_0.5` `ok_mu_0.7` `worst_ok` `total_ok` |
| [screen.csv](../week2/screen.csv) | 2,331 | 整数偏移筛选回合 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [validation.csv](../week2/validation.csv) | 480 | 半整数偏移配对复测 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |

### 图像、视频与几何文件

- [baseline.stl](../week2/baseline.stl)　5,641 字节
- [geometry.png](../week2/geometry.png)　217,572 字节
- [selected.stl](../week2/selected.stl)　5,637 字节
- [validation.png](../week2/validation.png)　238,603 字节

<a id="w3"></a>

## 第 3 周 · 动态夹具与释放前复查

[本周报告](../week3/README.md) · [回到索引](#directory)

`case, policy` 标识一个回合，`suite` 标出主网格、压力或留出。`start` 为初始偏移，`early, late, after` 为分阶段增量。`bias` 是毫米平移偏差，`scale` 是比例。末次横向指令 `final_cmd_mm` 与实际工件误差分别记录。

用相同键选取观察表，按 `time_s` 排序。`orange_px` 可以非零但 `part_mm` 为空，例如低位时没有按悬停平面计算工件位置。`recovery` 标记进入恢复过程，结局另读 `outcome`。固定策略无需观测，连接时保留没有观测行的回合。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [observations.csv](../week3/observations.csv) | 4,137 | 实际发生的一次观测与动作 | `case` `policy` `time_s` `green_px` `orange_px` `marker_mm` `part_mm` `action` `target_mm` |
| [runs.csv](../week3/runs.csv) | 1,728 | 脚本与策略的最终结果 | `case` `suite` `start` `early` `late` `bias` `occlusion` `after` `scale` `policy` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |

### 图像、视频与几何文件

- [feedback.png](../week3/feedback.png)　174,215 字节
- [performance.png](../week3/performance.png)　342,590 字节
- [recovery.mp4](../week3/recovery.mp4)　1,230,586 字节

<a id="w4"></a>

## 第 4 周 · 单轴 CNN 模仿学习

[本周报告](../week4/README.md) · [回到索引](#directory)

`labels.frame` 从零开始索引 `expert.npz` 的 `rgb`。按 `episode` 回查同一连续脚本和 `split`，训练和验证先按轨迹分组。`valid=0` 时 `residual_mm` 可为空，这些图仍提供可见性分类监督。`training` 的点按 `variant, seed, epoch` 识别。

主测用 `case, domain, method` 关联动作和回合，`time_s` 区分同一回合不同动作。`stress_` 是看过换色结果后新增的一组脚本，编号从头开始。不要把追加组与主组同号工况配成一对。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [actions.csv](../week4/actions.csv) | 3,348 | 主测一次悬停决策 | `case` `domain` `method` `time_s` `residual_mm` `confidence` `action` `target_mm` |
| [episodes.csv](../week4/episodes.csv) | 1,400 | 专家示范的一次完整抓放 | `episode` `split` `start` `early` `late` `bias` `occlusion` `after` `scale` `policy` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [labels.csv](../week4/labels.csv) | 4,076 | 一幅裁剪图的监督量 | `frame` `episode` `split` `time_s` `green_px` `orange_px` `marker_mm` `part_mm` `action` `target_mm` `valid` `residual_mm` |
| [rollouts.csv](../week4/rollouts.csv) | 1,200 | 主测一次真实闭环执行 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [scores.csv](../week4/scores.csv) | 20 | 主测条件与策略汇总 | `domain` `method` `attempts` `ok` `unseated` `reject` `miss` `slip` `success_pct` `release_mae_mm` |
| [stress_actions.csv](../week4/stress_actions.csv) | 738 | 叠加扰动的一次悬停决策 | `case` `domain` `method` `time_s` `residual_mm` `confidence` `action` `target_mm` |
| [stress_rollouts.csv](../week4/stress_rollouts.csv) | 300 | 追加脚本的一次执行 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [stress_scores.csv](../week4/stress_scores.csv) | 5 | 追加组各策略表现 | `domain` `method` `attempts` `ok` `unseated` `reject` `miss` `slip` `success_pct` `release_mae_mm` |
| [training.csv](../week4/training.csv) | 240 | 模型种子与轮次的损失和验证误差 | `variant` `seed` `epoch` `train_loss` `dev_loss` `dev_mae_mm` `dev_p95_mm` `dev_wrong_visibility` |

### 数组与检查点

[aug.npz](../week4/aug.npz) · [plain.npz](../week4/plain.npz)　每份含 10 个数组，合计 2,469 个元素。`scale` float32 (2,) · `columns` float32 (64,) · `features.0.weight` float32 (12, 3, 3, 3) · `features.0.bias` float32 (12,) · `features.2.weight` float32 (16, 12, 3, 3) · `features.2.bias` float32 (16,) · `features.4.weight` float32 (16, 16, 1, 1) · `features.4.bias` float32 (16,) · `features.6.weight` float32 (3, 16, 1, 1) · `features.6.bias` float32 (3,)。

[expert.npz](../week4/expert.npz)　每份含 1 个数组，合计 37,564,416 个元素。`rgb` uint8 (4076, 48, 64, 3)。

### 配置、日志与模型文件

- [training.json](../week4/training.json)　训练配置、运行设备与相应记录，顶层键为 `gpu` `torch` `cuda` `params` `epochs` `batch` `seeds` `plain` `aug` `seconds` `peak_allocated_mib`

### 图像、视频与几何文件

- [generalization.png](../week4/generalization.png)　321,715 字节
- [learning.png](../week4/learning.png)　171,860 字节
- [stress.png](../week4/stress.png)　183,096 字节

<a id="w5"></a>

## 第 5 周 · 置信度融合与相机偏差

[本周报告](../week5/README.md) · [回到索引](#directory)

校准、主测、旋转复测分别使用 `cal_`、无前缀、`roll_`。只在同一组里按 `case, domain, method` 连接回合和帧，再按 `time_s` 排序。`geo, cnn` 是两个估计，`geo_bin, cnn_bin` 是所属可靠性组，`route` 表示最终采用哪路，`residual_mm` 才是控制器收到的修正依据。

`visible` 表示网络可见性输出，`spread` 和 `instability` 描述标记分布及预测稳定性。`confidence.json` 保存估计器分组与门槛。`truth_mm` 在动作前按槽减工件记录，`release_error_mm` 在松爪前按反方向记录。旋转复测可对照脚本的 `roll` 与帧上的 `angle_deg`。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [cal_frames.csv](../week5/cal_frames.csv) | 707 | 校准帧的各路估计与真值 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` |
| [cal_runs.csv](../week5/cal_runs.csv) | 240 | 校准脚本和结局 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [frames.csv](../week5/frames.csv) | 3,656 | 主测图像的可靠性与路由 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` |
| [paired.csv](../week5/paired.csv) | 15 | 混合策略相对基线的配对差 | `domain` `baseline` `wins` `losses` `delta_pp` `lo` `hi` |
| [roll_frames.csv](../week5/roll_frames.csv) | 1,840 | 反向旋转估计与决策 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` `angle_deg` |
| [roll_runs.csv](../week5/roll_runs.csv) | 640 | 旋转复测回合 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [roll_scores.csv](../week5/roll_scores.csv) | 12 | 旋转复测分组汇总 | `domain` `method` `trials` `ok` `reject` `unseated` `miss` `slip` `pct` `releases` `mae_mm` `p95_mm` `over_1mm` `common` `common_mae_mm` `used` `within_1mm` `geo` `cnn` `blend` `wait` |
| [runs.csv](../week5/runs.csv) | 1,280 | 主测条件、扰动及放料结果 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [scores.csv](../week5/scores.csv) | 20 | 主测各组与共同放行精度 | `domain` `method` `trials` `ok` `reject` `unseated` `miss` `slip` `pct` `releases` `mae_mm` `p95_mm` `over_1mm` `common` `common_mae_mm` `used` `within_1mm` `geo` `cnn` `blend` `wait` |
| [thresholds.csv](../week5/thresholds.csv) | 8 | 候选门槛下的覆盖与命中 | `threshold` `total` `used` `good` `precision` |

### 配置、日志与模型文件

- [confidence.json](../week5/confidence.json)　几何分组、网络分组和采用阈值，顶层键为 `geo` `cnn` `threshold`

### 图像、视频与几何文件

- [overview.png](../week5/overview.png)　717,333 字节
- [rotation.png](../week5/rotation.png)　182,013 字节

<a id="w6"></a>

## 第 6 周 · 接触探测与残差 PPO

[本周报告](../week6/README.md) · [回到索引](#directory)

主目录对应 PPO 种子 601。子目录 611、621 各自保存训练、验证和动作网络。`seed_runs` 与 `seed_scores` 用 `method` 保存种子编号，主测的同名字段存策略名。训练进度按 `update` 标识，`transitions` 是策略转移计数。

用 `case, domain, method` 关联主测与 `contacts`，再按 `stage` 读取探测序列。左右载荷包含噪声，`request_mm` 是策略要求，`dx_mm` 是限幅后位移，`before_mm, after_mm` 是评估器测得的相对误差。没有探测行的回合可能直接释放或在视觉阶段拒放。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [611/dev.csv](../week6/611/dev.csv) | 9 | 611 号种子 · 定期验证与选模依据 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [611/train.csv](../week6/611/train.csv) | 80 | 611 号种子 · 一次 PPO 更新及采样回报 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |
| [621/dev.csv](../week6/621/dev.csv) | 9 | 621 号种子 · 定期验证与选模依据 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [621/train.csv](../week6/621/train.csv) | 80 | 621 号种子 · 一次 PPO 更新及采样回报 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |
| [contacts.csv](../week6/contacts.csv) | 1,925 | 一次下探、载荷和纠偏 | `case` `domain` `method` `stage` `left_N` `right_N` `z_mm` `active` `request_mm` `dx_mm` `before_mm` `after_mm` |
| [dev.csv](../week6/dev.csv) | 9 | 定期验证与选模依据 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [paired.csv](../week6/paired.csv) | 4 | 主 PPO 对照各基线的配对差 | `baseline` `wins` `losses` `gain_pp` `lo` `hi` |
| [runs.csv](../week6/runs.csv) | 1,600 | 完整动作分支及传感条件 | `case` `domain` `occlusion` `after_mm` `rail_mu` `noise_N` `visual_cmd_mm` `method` `outcome` `initial_error_mm` `release_error_mm` `final_cmd_mm` `final_z_mm` `probes` `moves` `peak_N` `sim_s` |
| [scores.csv](../week6/scores.csv) | 30 | 策略按扰动分组的表现 | `domain` `method` `attempts` `ok` `reject` `slip` `unseated` `success_pct` `releases` `within` `mae_mm` `p95_mm` `avg_s` `max_load_N` |
| [seed_runs.csv](../week6/seed_runs.csv) | 960 | 三个训练种子的闭环回合 | `case` `domain` `occlusion` `after_mm` `rail_mu` `noise_N` `visual_cmd_mm` `method` `outcome` `initial_error_mm` `release_error_mm` `final_cmd_mm` `final_z_mm` `probes` `moves` `peak_N` `sim_s` |
| [seed_scores.csv](../week6/seed_scores.csv) | 18 | 三个种子的分组复测 | `domain` `method` `attempts` `ok` `reject` `slip` `unseated` `success_pct` `releases` `within` `mae_mm` `p95_mm` `avg_s` `max_load_N` |
| [train.csv](../week6/train.csv) | 80 | 一次 PPO 更新及采样回报 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |

### 数组与检查点

[611/actor.npz](../week6/611/actor.npz) · [621/actor.npz](../week6/621/actor.npz) · [actor.npz](../week6/actor.npz)　每份含 6 个数组，合计 1,577 个元素。`0.weight` float32 (32, 6) · `0.bias` float32 (32,) · `2.weight` float32 (32, 32) · `2.bias` float32 (32,) · `4.weight` float32 (9, 32) · `4.bias` float32 (9,)。

### 配置、日志与模型文件

- [611/training.json](../week6/611/training.json)　训练配置、运行设备与相应记录，部分键为 `gpu` `torch` `cuda` `actor_params` `seed` `updates` `batch` `epochs` `gamma` `best_update` `seconds` `peak_allocated_mib`
- [621/training.json](../week6/621/training.json)　训练配置、运行设备与相应记录，部分键为 `gpu` `torch` `cuda` `actor_params` `seed` `updates` `batch` `epochs` `gamma` `best_update` `seconds` `peak_allocated_mib`
- [training.json](../week6/training.json)　训练配置、运行设备与相应记录，部分键为 `gpu` `torch` `cuda` `actor_params` `seed` `updates` `batch` `epochs` `gamma` `best_update` `seconds` `peak_allocated_mib`

### 图像、视频与几何文件

- [assembly.png](../week6/assembly.png)　272,196 字节
- [learning.png](../week6/learning.png)　214,517 字节
- [touch.mp4](../week6/touch.mp4)　772,426 字节

<a id="w7"></a>

## 第 7 周 · ROS 2 跨进程控制

[本周报告](../week7/README.md) · [回到索引](#directory)

无前缀是参考、噪声、延迟、动力学与组合条件的主批。`local_` 是新脚本上的本机延迟预算复测。回合键为 `case, domain, method`。`last_rgb_s` 对应最后读取的图像，`last_est_mm` 与 `last_truth_mm` 位于同一决策时刻。`delay_ms` 是仿真中施加的延迟。

`timing` 用 `stream, sensor, stage` 标识实际请求。相同视觉流可被不同动作策略复用，不能把往返记录按策略数简单复制。`rtt_ms−policy_ms` 给出单次回调外耗时，先逐条计算再聚合。`latency` 的 `n` 表示请求数。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [latency.csv](../week7/latency.csv) | 6 | 按传感类别和计时范围汇总 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [local_latency.csv](../week7/local_latency.csv) | 6 | 追加组实测分位数 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [local_runs.csv](../week7/local_runs.csv) | 288 | 本机延迟预算的配对回合 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `delay_ms` `pixel_sd` `load_sd` `z_sd` `mass_ratio` `gain_ratio` `rail_mu` `last_rgb_s` `vision_action` `last_est_mm` `last_truth_mm` `visual_cmd_mm` `initial_error_mm` `outcome` `release_error_mm` `sim_s` `moves` `probes` `final_z_mm` `probe_ms` |
| [local_scores.csv](../week7/local_scores.csv) | 12 | 追加组按条件与策略汇总 | `domain` `method` `n` `ok` `reject` `unseated` `slip` `miss` `success_pct` `released` `within` `mae_mm` `p95_mm` `avg_s` |
| [local_timing.csv](../week7/local_timing.csv) | 727 | 追加组实际请求 | `case` `domain` `stream` `stage` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |
| [runs.csv](../week7/runs.csv) | 864 | 跨进程工况及一次执行结果 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `delay_ms` `pixel_sd` `load_sd` `z_sd` `mass_ratio` `gain_ratio` `rail_mu` `last_rgb_s` `vision_action` `last_est_mm` `last_truth_mm` `visual_cmd_mm` `initial_error_mm` `outcome` `release_error_mm` `sim_s` `moves` `probes` `final_z_mm` |
| [scores.csv](../week7/scores.csv) | 28 | 策略与延迟条件汇总 | `domain` `method` `n` `ok` `reject` `unseated` `slip` `miss` `success_pct` `released` `within` `mae_mm` `p95_mm` `avg_s` |
| [timing.csv](../week7/timing.csv) | 2,168 | 一条实际图像或接触请求 | `case` `domain` `stream` `stage` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |

### 配置、日志与模型文件

- [local_runtime.json](../week7/local_runtime.json)　ROS 中间件与运行环境，顶层键为 `python` `mujoco` `rclpy` `rmw` `fastdds` `nodes` `topics` `seconds` `replies` `stale`
- [runtime.json](../week7/runtime.json)　ROS 中间件与运行环境，顶层键为 `python` `mujoco` `rclpy` `rmw` `fastdds` `nodes` `topics` `seconds` `replies` `stale`

### 图像、视频与几何文件

- [latency.png](../week7/latency.png)　241,741 字节
- [robustness.png](../week7/robustness.png)　223,269 字节

<a id="w8"></a>

## 第 8 周 · SO-101 迁移与关节审计

[本周报告](../week8/README.md) · [回到索引](#directory)

`robot, case, method` 定位一次主试验。`probes` 对应 SO-101 的接触分支，用 `case, method, stage` 追踪。`left_N, right_N` 与网络实际收到的 `input_l, input_r` 在开关化分支不同。`camera` 仅改变复查画面，`jaw` 以工件宽度和闭合刻度配对，不能与整机回合按行对齐。

`joints` 来自 30 号分步案例，`sim_s` 每行递增 0.02 s。每对 `cmd_*` 与 `enc_*` 分别代表本周期指令与周期末模拟读数，单位 rad。`dryrun.json` 列出话题、进程和审计对数。`first_` 保留首次计时，和后一次单独报告。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [camera.csv](../week8/camera.csv) | 168 | 相机平移或遮挡的一次复查 | `case` `mode` `method` `outcome` `initial_error_mm` `release_error_mm` `sim_s` `probes` `moves` `camera_shift_mm` `peak_N` |
| [first_latency.csv](../week8/first_latency.csv) | 6 | 首次往返分位数 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [first_timing.csv](../week8/first_timing.csv) | 792 | 第一次运行的请求 | `robot` `case` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |
| [jaw.csv](../week8/jaw.csv) | 25 | 单个工件宽度和闭合刻度 | `width_mm` `offset_ticks` `cmd_rad` `carried` `x_mm` `z_mm` |
| [joints.csv](../week8/joints.csv) | 621 | 一个模拟关节反馈周期 | `sim_s` `cmd_shoulder_pan` `cmd_shoulder_lift` `cmd_elbow_flex` `cmd_wrist_flex` `cmd_wrist_roll` `cmd_gripper` `enc_shoulder_pan` `enc_shoulder_lift` `enc_elbow_flex` `enc_wrist_flex` `enc_wrist_roll` `enc_gripper` |
| [latency.csv](../week8/latency.csv) | 6 | 第二次往返分位数 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [probes.csv](../week8/probes.csv) | 324 | 一次探测及其输入编码 | `case` `method` `stage` `left_N` `right_N` `input_l` `input_r` `encoder_z_mm` `dx_mm` `peak_N` |
| [runs.csv](../week8/runs.csv) | 294 | 两平台的策略分支 | `robot` `case` `early` `late` `after` `method` `outcome` `initial_error_mm` `release_error_mm` `sim_s` `probes` `moves` `peak_N` `camera_shift_mm` |
| [scores.csv](../week8/scores.csv) | 7 | 放料误差、周期与载荷汇总 | `robot` `method` `n` `ok` `reject` `released` `within` `mae_mm` `avg_s` `p95_peak_N` `worst_N` |
| [timing.csv](../week8/timing.csv) | 792 | 第二次运行的请求 | `robot` `case` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |

### 配置、日志与模型文件

- [dryrun.json](../week8/dryrun.json)　关节话题、控制节点与配对审计，部分键为 `case` `method` `outcome` `initial_error_mm` `release_error_mm` `sim_s` `probes` `moves` `camera_shift_mm` `peak_N` `topics` `verified_pairs`
- [sha256.txt](../week8/sha256.txt)　上游资产校验清单，共 20 项，路径相对本地缓存根目录

### 图像、视频与几何文件

- [calibration.png](../week8/calibration.png)　172,433 字节
- [cell.png](../week8/cell.png)　392,019 字节
- [so101.mp4](../week8/so101.mp4)　2,543,974 字节
- [transfer.png](../week8/transfer.png)　254,137 字节

<a id="w9"></a>

## 第 9 周 · 平面位姿与偏航纠偏

[本周报告](../week9/README.md) · [回到索引](#directory)

主回合用 `robot, case, domain, method` 定位。`initial_*` 是夹具初态，`drift_*` 为下降中追加量。`image_x, image_y` 是像素扰动，`roll_deg` 是图像旋转。`high_*`、`low_*` 与追加表的 `extra_*` 分别对应高位、低位和第三次估计，缺少某阶段时留空。

`command_*` 是最后动作指令。`before_*` 和 `xy_mm, yaw_deg` 记录复查前与松爪前的实际偏差。`yaw.csv` 用 `mu, robot, initial_yaw, method` 比较中心固定的角度扫描，`heldout` 使用另一批大偏移和高摩擦脚本。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [heldout.csv](../week9/heldout.csv) | 144 | 大角度下允许再次复查的回合 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `extra_x` `extra_y` `extra_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |
| [runs.csv](../week9/runs.csv) | 1,280 | 主组的一次位姿控制 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |
| [scores.csv](../week9/scores.csv) | 50 | 按平台、域与方法汇总 | `robot` `domain` `method` `n` `ok` `success_pct` `reject` `slip` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `avg_s` |
| [yaw.csv](../week9/yaw.csv) | 300 | 固定中心的角度和摩擦组合 | `mu` `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |

### 图像、视频与几何文件

- [boundary.png](../week9/boundary.png)　222,919 字节
- [performance.png](../week9/performance.png)　287,579 字节
- [placement.png](../week9/placement.png)　694,612 字节
- [pose.mp4](../week9/pose.mp4)　2,425,365 字节

<a id="w10"></a>

## 第 10 周 · 无标记三自由度模仿学习

[本周报告](../week10/README.md) · [回到索引](#directory)

`labels.frame` 对应 `demos.npz` 中的图像，`episode, stage` 标明同一轨迹的高低位两帧。训练目标 `label_*` 为当帧未限幅残差，`cmd_*` 为限幅后的累计指令。`aug.npz` 与第 4 周同名，模型输入尺寸和输出维数不同。

评测按 `robot, case, domain, method` 配对。首次动作改变第二张图。`green` 是工件材质的绿色分量，`mu` 是槽壁摩擦。`heldout_runs.routes` 记录轮廓和网络分支的使用顺序。主测与回退追加组使用不同的基础脚本。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [heldout_runs.csv](../week10/heldout_runs.csv) | 288 | 轮廓失败时回退的轨迹 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `routes` |
| [heldout_scores.csv](../week10/heldout_scores.csv) | 30 | 追加组各方法的汇总 | `robot` `domain` `method` `n` `ok` `success_pct` `released` `reject` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [labels.csv](../week10/labels.csv) | 4,608 | 示范帧与教师三轴目标 | `frame` `episode` `split` `stage` `label_x` `label_y` `label_yaw` `cmd_x` `cmd_y` `cmd_yaw` |
| [runs.csv](../week10/runs.csv) | 960 | 主测闭环回合 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` |
| [scores.csv](../week10/scores.csv) | 50 | 主测的策略分组 | `robot` `domain` `method` `n` `ok` `success_pct` `released` `reject` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [training.csv](../week10/training.csv) | 195 | RGB 或掩膜模型的一轮训练 | `variant` `epoch` `train_loss` `val_loss` `xy_mm` `yaw_deg` `high_xy_mm` `low_xy_mm` `high_yaw_deg` `low_yaw_deg` |

### 数组与检查点

[aug.npz](../week10/aug.npz) · [mask.npz](../week10/mask.npz) · [plain.npz](../week10/plain.npz)　每份含 28 个数组，合计 327,447 个元素。示例键与形状为 `encoder.0.weight` float32 (16, 3, 5, 5) · `encoder.1.weight` float32 (16,) · `encoder.1.bias` float32 (16,) · `head.3.weight` float32 (3, 128) · `head.3.bias` float32 (3,)。

[demos.npz](../week10/demos.npz)　每份含 1 个数组，合计 173,408,256 个元素。`rgb` uint8 (4608, 112, 112, 3)。

### 配置、日志与模型文件

- [training.json](../week10/training.json)　训练配置、运行设备与相应记录，部分键为 `gpu` `torch` `cuda` `parameters` `seed` `batch` `epochs` `train_frames` `val_frames` `dataset_sha256` `plain` `aug`

### 图像、视频与几何文件

- [learning.png](../week10/learning.png)　373,463 字节
- [placement.png](../week10/placement.png)　692,581 字节
- [pose.mp4](../week10/pose.mp4)　3,132,745 字节
- [results.png](../week10/results.png)　291,290 字节

<a id="w11"></a>

## 第 11 周 · 小样本迁移与遗忘

[本周报告](../week11/README.md) · [回到索引](#directory)

`labels` 用 `pool, index` 定位一条 SO-101 示范，再用 `stage` 区分两个动作时刻。图像用全局 `frame` 索引。`budget` 数完整轨迹，同池预算 10、50、100、200 条是递增前缀。`weights` 的 `method, budget, pool` 唯一标识权重，文件名按这三列顺序组成。零样本复用第 10 周的增强权重。

`runs` 再保留 `robot, case, domain` 才能追踪单个测试。`by_pool` 分开三个示范来源，`scores` 合并来源。`color_pairs` 中的 `inside, outside` 按运动能力区域分组，`lost, gained` 为配对翻转数。`heldout_` 组冻结权重，比较原色与换色。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [by_pool.csv](../week11/by_pool.csv) | 370 | 保留示范池的主测得分 | `robot` `domain` `method` `budget` `pool` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [color_pairs.csv](../week11/color_pairs.csv) | 24 | 按运动范围区分的颜色配对变化 | `robot` `method` `region` `n` `original_ok` `changed_ok` `lost` `gained` |
| [heldout_by_pool.csv](../week11/heldout_by_pool.csv) | 40 | 留出按池统计 | `robot` `domain` `method` `budget` `pool` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [heldout_runs.csv](../week11/heldout_runs.csv) | 960 | 原色和换色的留出回合 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `budget` `pool` |
| [heldout_scores.csv](../week11/heldout_scores.csv) | 16 | 留出跨池合计 | `robot` `domain` `method` `budget` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `min_pct` `max_pct` |
| [labels.csv](../week11/labels.csv) | 1,200 | 目标平台图像与专家示范 | `frame` `episode` `split` `stage` `label_x` `label_y` `label_yaw` `cmd_x` `cmd_y` `cmd_yaw` `pool` `index` |
| [runs.csv](../week11/runs.csv) | 3,552 | 每个模型和测试脚本的闭环回合 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `budget` `pool` |
| [scores.csv](../week11/scores.csv) | 130 | 跨池合计的主测得分 | `robot` `domain` `method` `budget` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `min_pct` `max_pct` |
| [training.csv](../week11/training.csv) | 216 | 各模型的中途损失与源域误差 | `method` `budget` `pool` `step` `loss` `train_xy_mm` `train_yaw_deg` `scara_val_xy_mm` `scara_val_yaw_deg` |
| [weights.csv](../week11/weights.csv) | 36 | 最终权重、耗时和文件摘要 | `method` `budget` `pool` `trainable` `seconds` `sha256` |

### 数组与检查点

[so101.npz](../week11/so101.npz)　每份含 1 个数组，合计 45,158,400 个元素。`rgb` uint8 (1200, 112, 112, 3)。

[微调权重目录](../week11/weights/)共 36 个文件。每个文件包含 28 个数组，合计 327,447 个元素。示例键与形状为 `encoder.0.weight` float32 (16, 3, 5, 5) · `encoder.1.weight` float32 (16,) · `encoder.1.bias` float32 (16,) · `head.3.weight` float32 (3, 128) · `head.3.bias` float32 (3,)。下表按策略、预算和池号选择文件。可用 [weights.csv](../week11/weights.csv) 中的文件摘要检查本地副本。

| 更新方式 | 示范条数 | 池 1101 | 池 1102 | 池 1103 |
| --- | ---: | --- | --- | --- |
| 全量 | 10 | [full_10_1101.npz](../week11/weights/full_10_1101.npz) | [full_10_1102.npz](../week11/weights/full_10_1102.npz) | [full_10_1103.npz](../week11/weights/full_10_1103.npz) |
| 全量 | 50 | [full_50_1101.npz](../week11/weights/full_50_1101.npz) | [full_50_1102.npz](../week11/weights/full_50_1102.npz) | [full_50_1103.npz](../week11/weights/full_50_1103.npz) |
| 全量 | 100 | [full_100_1101.npz](../week11/weights/full_100_1101.npz) | [full_100_1102.npz](../week11/weights/full_100_1102.npz) | [full_100_1103.npz](../week11/weights/full_100_1103.npz) |
| 全量 | 200 | [full_200_1101.npz](../week11/weights/full_200_1101.npz) | [full_200_1102.npz](../week11/weights/full_200_1102.npz) | [full_200_1103.npz](../week11/weights/full_200_1103.npz) |
| 冻结编码器 | 10 | [frozen_10_1101.npz](../week11/weights/frozen_10_1101.npz) | [frozen_10_1102.npz](../week11/weights/frozen_10_1102.npz) | [frozen_10_1103.npz](../week11/weights/frozen_10_1103.npz) |
| 冻结编码器 | 50 | [frozen_50_1101.npz](../week11/weights/frozen_50_1101.npz) | [frozen_50_1102.npz](../week11/weights/frozen_50_1102.npz) | [frozen_50_1103.npz](../week11/weights/frozen_50_1103.npz) |
| 冻结编码器 | 100 | [frozen_100_1101.npz](../week11/weights/frozen_100_1101.npz) | [frozen_100_1102.npz](../week11/weights/frozen_100_1102.npz) | [frozen_100_1103.npz](../week11/weights/frozen_100_1103.npz) |
| 冻结编码器 | 200 | [frozen_200_1101.npz](../week11/weights/frozen_200_1101.npz) | [frozen_200_1102.npz](../week11/weights/frozen_200_1102.npz) | [frozen_200_1103.npz](../week11/weights/frozen_200_1103.npz) |
| 联合 | 10 | [joint_10_1101.npz](../week11/weights/joint_10_1101.npz) | [joint_10_1102.npz](../week11/weights/joint_10_1102.npz) | [joint_10_1103.npz](../week11/weights/joint_10_1103.npz) |
| 联合 | 50 | [joint_50_1101.npz](../week11/weights/joint_50_1101.npz) | [joint_50_1102.npz](../week11/weights/joint_50_1102.npz) | [joint_50_1103.npz](../week11/weights/joint_50_1103.npz) |
| 联合 | 100 | [joint_100_1101.npz](../week11/weights/joint_100_1101.npz) | [joint_100_1102.npz](../week11/weights/joint_100_1102.npz) | [joint_100_1103.npz](../week11/weights/joint_100_1103.npz) |
| 联合 | 200 | [joint_200_1101.npz](../week11/weights/joint_200_1101.npz) | [joint_200_1102.npz](../week11/weights/joint_200_1102.npz) | [joint_200_1103.npz](../week11/weights/joint_200_1103.npz) |

### 配置、日志与模型文件

- [runtime.json](../week11/runtime.json)　训练配置、运行设备与相应记录，顶层键为 `gpu` `torch` `cuda` `steps` `target_batch` `joint_source_batch` `lr` `base_sha256` `so101_sha256` `scara_sha256` `peak_mib` `seconds`

### 图像、视频与几何文件

- [accuracy.png](../week11/accuracy.png)　224,993 字节
- [domains.png](../week11/domains.png)　313,605 字节
- [placement.png](../week11/placement.png)　441,856 字节
- [pose.mp4](../week11/pose.mp4)　3,130,063 字节
- [transfer.png](../week11/transfer.png)　196,040 字节

<a id="w12"></a>

## 第 12 周 · 主动感知与 DAgger

[本周报告](../week12/README.md) · [回到索引](#directory)

每轮的 `round1, round2` 各只保存当轮新增状态。用 `robot, round, case, stage` 标识来源。`expert_*` 是清晰标记图给出的参考量，`learner_*` 反映采样策略，`cnn_*, geom_*, slot_*, cmd_*` 是输入特征来源。第二轮训练合并两轮数据，模型数组的首维是五个成员。

开发与最终数据以前缀区分。正式复测的 `test_runs` 按 `robot, case, domain, method` 找到尝试并联到 `test_checks`。`check` 是低位复查序号，`frames` 在复查表中是该次读取数，在回合表中为总数。`moved` 标记是否实际修正，`flagged` 标记最初分歧。`error_mm, error_deg` 描述估计误差，`before_mm, before_deg` 是动作前真实位姿偏差。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [checks.csv](../week12/checks.csv) | 3,554 | 开发组 · 每次低位检查 | `robot` `case` `domain` `method` `check` `frames` `moved` `flagged` `est_x` `est_y` `est_yaw` `sd_x` `sd_y` `sd_yaw` `before_mm` `before_deg` `error_mm` `error_deg` |
| [effects.csv](../week12/effects.csv) | 24 | 开发组 · 配对增益和区间 | `robot` `domain` `baseline` `method` `scripts` `gained` `lost` `pp` `lo` `hi` |
| [risk.csv](../week12/risk.csv) | 8 | 开发组 · 分歧分组和估计超差 | `robot` `domain` `flag` `n` `misses` `miss_pct` |
| [round1.csv](../week12/round1.csv) | 768 | 首轮访问状态和专家标签 | `robot` `round` `case` `stage` `cnn_x` `cnn_y` `cnn_yaw` `geom_x` `geom_y` `geom_yaw` `slot_x` `slot_y` `slot_yaw` `cmd_x` `cmd_y` `cmd_yaw` `have_slot` `have_part` `so101` `tilt` `expert_x` `expert_y` `expert_yaw` `learner_x` `learner_y` `learner_yaw` |
| [round2.csv](../week12/round2.csv) | 768 | 第二轮新增状态和标签 | `robot` `round` `case` `stage` `cnn_x` `cnn_y` `cnn_yaw` `geom_x` `geom_y` `geom_yaw` `slot_x` `slot_y` `slot_yaw` `cmd_x` `cmd_y` `cmd_yaw` `have_slot` `have_part` `so101` `tilt` `expert_x` `expert_y` `expert_yaw` `learner_x` `learner_y` `learner_yaw` |
| [runs.csv](../week12/runs.csv) | 2,304 | 开发组 · 一次低位策略的完整执行 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `mu` `command_x` `command_y` `command_yaw` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `checks` `frames` `moves` `sim_s` |
| [scores.csv](../week12/scores.csv) | 128 | 开发组 · 策略与条件的计数、误差、成本 | `robot` `domain` `method` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `mean_checks` `mean_frames` `mean_moves` `mean_sim_s` `n1` `n2` `n3` `both_and_ok` |
| [test_checks.csv](../week12/test_checks.csv) | 3,994 | 最终复测 · 每次低位检查 | `robot` `case` `domain` `method` `check` `frames` `moved` `flagged` `est_x` `est_y` `est_yaw` `sd_x` `sd_y` `sd_yaw` `before_mm` `before_deg` `error_mm` `error_deg` |
| [test_effects.csv](../week12/test_effects.csv) | 40 | 最终复测 · 配对增益和区间 | `robot` `domain` `baseline` `method` `scripts` `gained` `lost` `pp` `lo` `hi` |
| [test_risk.csv](../week12/test_risk.csv) | 8 | 最终复测 · 分歧分组和估计超差 | `robot` `domain` `flag` `n` `misses` `miss_pct` |
| [test_runs.csv](../week12/test_runs.csv) | 2,592 | 最终复测 · 一次低位策略的完整执行 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `mu` `command_x` `command_y` `command_yaw` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `checks` `frames` `moves` `sim_s` |
| [test_scores.csv](../week12/test_scores.csv) | 144 | 最终复测 · 策略与条件的计数、误差、成本 | `robot` `domain` `method` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `mean_checks` `mean_frames` `mean_moves` `mean_sim_s` `n1` `n2` `n3` `both_and_ok` |

### 数组与检查点

[ensemble1.npz](../week12/ensemble1.npz) · [ensemble2.npz](../week12/ensemble2.npz)　每份含 6 个数组，合计 12,415 个元素。`w0` float32 (5, 16, 48) · `b0` float32 (5, 1, 48) · `w1` float32 (5, 48, 32) · `b1` float32 (5, 1, 32) · `w2` float32 (5, 32, 3) · `b2` float32 (5, 1, 3)。

### 配置、日志与模型文件

- [train1.json](../week12/train1.json)　聚合训练的基础权重、输入摘要与损失，部分键为 `seconds` `gpu` `cuda` `torch` `peak_mib` `members` `steps` `batch` `trajectories` `labels` `base_sha256` `datasets`
- [train2.json](../week12/train2.json)　聚合训练的基础权重、输入摘要与损失，部分键为 `seconds` `gpu` `cuda` `torch` `peak_mib` `members` `steps` `batch` `trajectories` `labels` `base_sha256` `datasets`

### 图像、视频与几何文件

- [conditions.png](../week12/conditions.png)　271,210 字节
- [cost.png](../week12/cost.png)　248,951 字节
- [placement.png](../week12/placement.png)　699,593 字节
- [pose.mp4](../week12/pose.mp4)　6,274,948 字节
- [precision.png](../week12/precision.png)　337,741 字节

<a id="w13"></a>

## 第 13 周 · SmolVLM 双语选槽

[本周报告](../week13/README.md) · [回到索引](#directory)

`images.npz` 每个 `frame` 一张 RGB 图，`labels` 每张图有多行指令，`layout` 从 A 到 D 依次列出颜色，`target` 是本句要求的位置。`template` 只在对应的模板集合内有意义。训练和验证先按颜色排列隔离，再生成图文对。

`physics` 的键为 `robot, scene, action`。同一张图的多个语言请求可以命中同一条物理分支。`predictions.correct` 看位置，`seated` 看实际选择的槽，`success` 看交集。英文双颜色阶段用 `contrast_*` 训练并在 `language` 比较。双语阶段使用 `bilingual_*`。同批比较按 `robot, frame, kind, target` 配对，`model` 区分检查点。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [bilingual.csv](../week13/bilingual.csv) | 5,376 | 两代权重在双语模板下的逐条结果 | `robot` `scene` `frame` `split` `kind` `instruction` `target` `model` `action` `correct` `success` |
| [bilingual_labels.csv](../week13/bilingual_labels.csv) | 2,496 | 双语阶段的监督对 | `robot` `scene` `frame` `split` `kind` `instruction` `target` |
| [bilingual_scores.csv](../week13/bilingual_scores.csv) | 28 | 双语阶段按模板族汇总 | `model` `robot` `kind` `n` `correct` `success` |
| [bilingual_training.csv](../week13/bilingual_training.csv) | 5 | 双语权重的验证过程 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |
| [contrast_labels.csv](../week13/contrast_labels.csv) | 1,248 | 英文干扰颜色训练与验证对 | `robot` `scene` `frame` `split` `kind` `instruction` `target` |
| [contrast_training.csv](../week13/contrast_training.csv) | 5 | 英文干扰色训练轮次 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |
| [labels.csv](../week13/labels.csv) | 1,984 | 单色语言模板、排列与目标槽 | `frame` `robot` `scene` `split` `group` `shift` `rep` `layout` `dx` `dy` `template` `instruction` `target` |
| [language.csv](../week13/language.csv) | 3,072 | 单色权重与干扰色权重预测 | `robot` `scene` `frame` `split` `kind` `instruction` `target` `model` `action` `correct` `success` |
| [language_scores.csv](../week13/language_scores.csv) | 16 | 各英文模板和中文诊断得分 | `model` `robot` `kind` `n` `correct` `success` |
| [physics.csv](../week13/physics.csv) | 384 | 给定平台、场景和所选位置的物理结果 | `robot` `scene` `split` `action` `error_mm` `held` `seated` `sim_s` |
| [predictions.csv](../week13/predictions.csv) | 5,760 | 主基线与消融的图文请求 | `robot` `scene` `frame` `template` `condition` `method` `instruction` `target` `action` `confidence` `correct` `seated` `success` |
| [scores.csv](../week13/scores.csv) | 50 | 初始阶段单条与四问得分 | `robot` `condition` `method` `n` `correct` `accuracy` `success` `success_pct` `sets` `all_four` `all_four_pct` |
| [training.csv](../week13/training.csv) | 12 | 单色 LoRA 每轮验证 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |

### 数组与检查点

[images.npz](../week13/images.npz)　每份含 1 个数组，合计 61,440,000 个元素。`rgb` uint8 (200, 320, 320, 3)。

[probe.npz](../week13/probe.npz)　每份含 4 个数组，合计 3,460 个元素。`mu` float32 (576,) · `sd` float32 (576,) · `w` float32 (4, 576) · `b` float32 (4,)。

### 配置、日志与模型文件

- [adapter/adapter_config.json](../week13/adapter/adapter_config.json)　PEFT 配置与基座标识，部分键为 `base_model_name_or_path` `revision` `r` `lora_alpha` `target_modules` `lora_dropout`
- [adapter/adapter_model.safetensors](../week13/adapter/adapter_model.safetensors)　120 个张量，共 460,800 个元素。60 × float32 (8, 576) · 30 × float32 (576, 8) · 30 × float32 (192, 8)。[查看模型卡](../week13/adapter/README.md)
- [bilingual/adapter_config.json](../week13/bilingual/adapter_config.json)　PEFT 配置与基座标识，部分键为 `base_model_name_or_path` `revision` `r` `lora_alpha` `target_modules` `lora_dropout`
- [bilingual/adapter_model.safetensors](../week13/bilingual/adapter_model.safetensors)　120 个张量，共 460,800 个元素。60 × float32 (8, 576) · 30 × float32 (576, 8) · 30 × float32 (192, 8)。[查看模型卡](../week13/bilingual/README.md)
- [bilingual_runtime.json](../week13/bilingual_runtime.json)　训练配置、运行设备与相应记录，顶层键为 `seed` `selected` `train_pairs` `val_pairs` `seconds` `gpu` `peak_mib`
- [contrast/adapter_config.json](../week13/contrast/adapter_config.json)　PEFT 配置与基座标识，部分键为 `base_model_name_or_path` `revision` `r` `lora_alpha` `target_modules` `lora_dropout`
- [contrast/adapter_model.safetensors](../week13/contrast/adapter_model.safetensors)　120 个张量，共 460,800 个元素。60 × float32 (8, 576) · 30 × float32 (576, 8) · 30 × float32 (192, 8)。[查看模型卡](../week13/contrast/README.md)
- [contrast_runtime.json](../week13/contrast_runtime.json)　训练配置、运行设备与相应记录，顶层键为 `seed` `selected` `train_pairs` `val_pairs` `seconds` `gpu` `peak_mib`
- [runtime.json](../week13/runtime.json)　训练配置、运行设备与相应记录，部分键为 `model` `revision` `gpu` `torch` `cuda` `train_pairs` `val_pairs` `epochs` `batch` `selected` `seed` `trainable`

### 图像、视频与几何文件

- [actions.mp4](../week13/actions.mp4)　1,671,317 字节
- [actions.png](../week13/actions.png)　361,413 字节
- [grounding.png](../week13/grounding.png)　172,896 字节
- [language.png](../week13/language.png)　188,583 字节

<a id="w14"></a>

## 第 14 周 · 连续位姿、松爪与编码器反馈

[本周报告](../week14/README.md) · [回到索引](#directory)

`images.npz` 有 480 张工位图。`labels` 每图四条指令，`features.npz` 的 `hidden, logits` 对应标签的行序，一条指令一行。不要用图号直接索引 1,920 行特征。`goal_*` 是评分目标。`routing` 记录离散最高分与四路连续权重，`actions` 记录执行前预测、各步增量和开爪输出。

按 `frame, slot, method` 标识物理试验。`runs, encoder, hard_encoder, oracle` 分开保存互补的执行方法，[统计程序](../continuous_report.py)合并四张表。`checks` 和 `hard_checks` 按检查点展开，用 `check` 排序，`observed_*` 为读数，`open_prob` 为这一检查点的开爪输出。`effects.csv`的变化单位为百分点。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [actions.csv](../week14/actions.csv) | 3,072 | 预测的连续位姿及分步动作 | `frame` `scene` `robot` `split` `slot` `method` `instruction` `pred_x` `pred_y` `pred_yaw` `steps` `step0_x` `step0_y` `step0_yaw` `open0` `step1_x` `step1_y` `step1_yaw` `open1` `step2_x` `step2_y` `step2_yaw` `open2` |
| [checks.csv](../week14/checks.csv) | 1,024 | 执行期间的一次编码器检查 | `robot` `frame` `scene` `slot` `split` `method` `check` `observed_x` `observed_y` `observed_yaw` `error_x` `error_y` `error_yaw` `open_prob` |
| [effects.csv](../week14/effects.csv) | 36 | 同图配对增益和置信区间 | `robot` `split` `baseline` `method` `frames` `gained` `lost` `delta_pp` `lo` `hi` |
| [encoder.csv](../week14/encoder.csv) | 512 | 含编码器反馈的回合 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [hard_checks.csv](../week14/hard_checks.csv) | 1,024 | 硬选槽的一次编码器检查 | `robot` `frame` `scene` `slot` `split` `method` `check` `observed_x` `observed_y` `observed_yaw` `error_x` `error_y` `error_yaw` `open_prob` |
| [hard_encoder.csv](../week14/hard_encoder.csv) | 1,024 | 硬选槽对应的反馈回合 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [jaw.csv](../week14/jaw.csv) | 3 | 按动作阶段比较开爪判断 | `group` `n` `opens` `correct` |
| [labels.csv](../week14/labels.csv) | 1,920 | 四槽图文和目标三轴位姿 | `frame` `robot` `scene` `split` `slot` `instruction` `goal_x` `goal_y` `goal_yaw` |
| [oracle.csv](../week14/oracle.csv) | 512 | 已知目标条件下的参考回合 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [routing.csv](../week14/routing.csv) | 512 | 硬选择与四路归一化权重 | `frame` `robot` `slot` `split` `hard_choice` `soft_top` `weight_A` `weight_B` `weight_C` `weight_D` |
| [runs.csv](../week14/runs.csv) | 3,072 | 预生成动作分支的物理结果 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [scores.csv](../week14/scores.csv) | 60 | 汇总四张执行表的最终统计 | `robot` `split` `method` `n` `ok` `success_pct` `within` `within_pct` `correct` `releases` `sim_s` `mean_xy_mm` `median_xy_mm` `p95_xy_mm` `correct_mean_xy_mm` `mean_yaw_deg` `median_yaw_deg` `p95_yaw_deg` `correct_mean_yaw_deg` |
| [training.csv](../week14/training.csv) | 15 | 连续网络训练与验证 | `step` `direct_xy` `direct_yaw` `spatial_xy` `spatial_yaw` `local_xy` `local_yaw` |

### 数组与检查点

[features.npz](../week14/features.npz)　每份含 2 个数组，合计 1,113,600 个元素。`hidden` float32 (1920, 576) · `logits` float32 (1920, 4)。

[images.npz](../week14/images.npz)　每份含 1 个数组，合计 147,456,000 个元素。`rgb` uint8 (480, 320, 320, 3)。

[policy.npz](../week14/policy.npz)　每份含 54 个数组，合计 316,388 个元素。示例键与形状为 `mu` float32 (576,) · `sd` float32 (576,) · `anchors` float32 (4, 3) · `grip.4.weight` float32 (1, 32) · `grip.4.bias` float32 (1,)。

### 配置、日志与模型文件

- [runtime.json](../week14/runtime.json)　训练配置、运行设备与相应记录，顶层键为 `gpu` `cuda` `torch` `seed` `train_frames` `val_frames` `steps` `selected` `batch` `seconds` `peak_mib` `parameters`

### 图像、视频与几何文件

- [continuous.mp4](../week14/continuous.mp4)　1,313,147 字节
- [example.png](../week14/example.png)　523,536 字节
- [feedback.png](../week14/feedback.png)　180,512 字节
- [precision.png](../week14/precision.png)　216,096 字节

<a id="w15"></a>

## 第 15 周 · 动作块、ACT 与 Flow Matching

[本周报告](../week15/README.md) · [回到索引](#directory)

`index.id` 和 `runs.id` 是 `plans.path`、`tracks.xy_mm` 的行号。试验一行对应一个特定方法的请求。在同一平台比较不同动作头时改用 `frame, slot`，跨平台按 `scene` 和同一指令配对。`choice` 是模型选中位置。`track_mm, track_deg` 衡量预测目标跟踪，`xy_mm, yaw_deg` 衡量实际松爪时相对真实目标的误差。

`experts` 是训练条件和残差块。`plans.path` 保存 16 个任务空间航点，`tracks.xy_mm` 额外包含悬停起点。`plans.noise` 按 256 个匹配请求保存初始噪声，再在两个平台复用，长度与 `id` 不同。`modes` 是多次采样的离线分析，`seeds` 是额外训练对照。`timings` 与 `joint` 的计时范围需结合 `scope` 解读。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [diversity.csv](../week15/diversity.csv) | 9 | 多次采样的双路线覆盖率 | `method` `seed` `requests` `draws` `left_pct` `right_pct` `center_pct` `both_pct` |
| [effects.csv](../week15/effects.csv) | 24 | 动作头配对精度与平滑度差值 | `robot` `split` `baseline` `method` `gains` `losses` `delta_pp` `low_pp` `high_pp` `delta_jerk` `low_jerk` `high_jerk` |
| [extra_runtime.csv](../week15/extra_runtime.csv) | 6 | 额外种子运行配置和耗时 | `method` `seed` `steps` `batch` `selected` `seconds` `peak_mib` `parameters` `gpu` `torch` `cuda` |
| [extra_training.csv](../week15/extra_training.csv) | 60 | 额外训练种子的检查点 | `method` `seed` `step` `loss` `val_xy` `val_yaw` |
| [index.csv](../week15/index.csv) | 2,560 | 执行编号、输入条件与预测目标跟踪 | `id` `method` `robot` `frame` `scene` `split` `slot` `instruction` `choice` `track_mm` `track_deg` |
| [joint.csv](../week15/joint.csv) | 96 | 两条图文处理路径的成对计时 | `method` `robot` `frame` `slot` `original_ms` `joint_ms` `max_delta` |
| [latency.csv](../week15/latency.csv) | 30 | 延迟的分位数汇总 | `scope` `method` `robot` `n` `p50_ms` `p95_ms` |
| [modes.csv](../week15/modes.csv) | 4,608 | 一个请求多次采样的路线计数 | `method` `seed` `robot` `frame` `slot` `draws` `left` `right` `both` `center` `std_mm` `mean_abs_mode_error_mm` |
| [runs.csv](../week15/runs.csv) | 2,560 | 动作块物理轨迹及最终评分 | `id` `method` `robot` `frame` `scene` `split` `slot` `instruction` `choice` `track_mm` `track_deg` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` `clipped` `jerk` `cmd_jerk` |
| [runtime.csv](../week15/runtime.csv) | 3 | 主模型参数量、选轮和计算环境 | `method` `seed` `steps` `batch` `selected` `seconds` `peak_mib` `parameters` `gpu` `torch` `cuda` |
| [scores.csv](../week15/scores.csv) | 30 | 各动作头的物理与运动表现 | `robot` `split` `method` `n` `correct` `ok` `success_pct` `within` `within_pct` `clipped` `mean_xy_mm` `median_xy_mm` `p95_xy_mm` `mean_yaw_deg` `median_yaw_deg` `p95_yaw_deg` `mean_jerk` `median_jerk` `p95_jerk` `mean_cmd_jerk` `median_cmd_jerk` `p95_cmd_jerk` `mean_track_mm` `median_track_mm` `p95_track_mm` `mean_track_deg` `median_track_deg` `p95_track_deg` `correct_xy_mm` `correct_yaw_deg` |
| [seeds.csv](../week15/seeds.csv) | 18 | 离线目标误差的种子比较 | `method` `seed` `robot` `n` `xy_mm` `yaw_deg` `p95_xy` `p95_yaw` |
| [timings.csv](../week15/timings.csv) | 1,820 | 一个计时样本 | `scope` `method` `trial` `robot` `frame` `slot` `ms` |
| [training.csv](../week15/training.csv) | 30 | 主训练检查点 | `method` `seed` `step` `loss` `val_xy` `val_yaw` |

### 数组与检查点

[act.npz](../week15/act.npz)　每份含 72 个数组，合计 171,091 个元素。示例键与形状为 `cls` float32 (1, 1, 64) · `query` float32 (1, 16, 64) · `cond.weight` float32 (64, 7) · `out.weight` float32 (3, 64) · `out.bias` float32 (3,)。

[experts.npz](../week15/experts.npz)　每份含 2 个数组，合计 140,800 个元素。`condition` float32 (2560, 7) · `residual` float32 (2560, 16, 3)。

[flow.npz](../week15/flow.npz)　每份含 9 个数组，合计 95,860 个元素。`freq` float32 (4,) · `net.0.weight` float32 (192, 64) · `net.0.bias` float32 (192,) · `net.2.weight` float32 (192, 192) · `net.2.bias` float32 (192,) · `net.4.weight` float32 (192, 192) · `net.4.bias` float32 (192,) · `net.6.weight` float32 (48, 192) · `net.6.bias` float32 (48,)。

[mlp.npz](../week15/mlp.npz)　每份含 8 个数组，合计 84,912 个元素。`net.0.weight` float32 (192, 7) · `net.0.bias` float32 (192,) · `net.2.weight` float32 (192, 192) · `net.2.bias` float32 (192,) · `net.4.weight` float32 (192, 192) · `net.4.bias` float32 (192,) · `net.6.weight` float32 (48, 192) · `net.6.bias` float32 (48,)。

[plans.npz](../week15/plans.npz)　每份含 2 个数组，合计 135,168 个元素。`path` float64 (2560, 16, 3) · `noise` float32 (256, 16, 3)。

[tracks.npz](../week15/tracks.npz)　每份含 1 个数组，合计 87,040 个元素。`xy_mm` float64 (2560, 17, 2)。

### 图像、视频与几何文件

- [chunks.mp4](../week15/chunks.mp4)　1,589,774 字节
- [example.png](../week15/example.png)　120,473 字节
- [routes.png](../week15/routes.png)　212,460 字节
- [tradeoff.png](../week15/tradeoff.png)　248,012 字节

<a id="w16"></a>

## 第 16 周 · 异步改令与双频控制

[本周报告](../week16/README.md) · [回到索引](#directory)

每个 `frame` 在 `decisions` 中有两次请求，按原始指令、修改指令排列。`slot` 为该次语义目标，`choice` 为选中槽。批量回合与周期表按 `frame, condition, mode` 连接。`target` 是受事件影响后的最终目标。`k` 从 0 到 15，`dx_px, dy_px` 是配准位移，`accepted` 表示是否接纳本次视觉估计。

[recovery/](../week16/recovery/) 是复用原场景调整配准规则的补测。`live` 与 `live_ticks` 使用另一条异步执行路径，按 `frame` 关联。`first_choice`、`choice` 与 `applied_k` 分开记录原目标、新目标和生效相位。`ready_ms` 以计划开始时刻为基准，批量表的 `ms` 只计更新函数。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [decisions.csv](../week16/decisions.csv) | 128 | 一次初始或改令图文请求 | `frame` `instruction` `slot` `choice` `ms` |
| [live.csv](../week16/live.csv) | 8 | 在线改令的完成或超时结果 | `frame` `initial` `revised` `target` `first_choice` `choice` `vlm_ms` `applied_k` `max_ready_ms` `misses` `outcome` `within` |
| [live_ticks.csv](../week16/live_ticks.csv) | 128 | 异步运行时一个航点的就绪记录 | `frame` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` `ready_ms` |
| [recovery/decisions.csv](../week16/recovery/decisions.csv) | 128 | 配准补测 · 一次初始或改令图文请求 | `frame` `instruction` `slot` `choice` `ms` |
| [recovery/runs.csv](../week16/recovery/runs.csv) | 128 | 配准补测 · 单次轨迹、终态与相位平滑度 | `frame` `condition` `mode` `split` `drift_mm` `target` `choice` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` `clipped` `jerk` `cmd_jerk` |
| [recovery/scores.csv](../week16/recovery/scores.csv) | 2 | 配准补测 · 按扰动和控制方式汇总 | `condition` `mode` `n` `correct` `seated` `within` `median_xy_mm` `mean_jerk` `ticks` `p50_ms` `p95_ms` `misses` |
| [recovery/ticks.csv](../week16/recovery/ticks.csv) | 2,048 | 配准补测 · 一个水平搬运相位的配准与指令 | `frame` `condition` `mode` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` |
| [runs.csv](../week16/runs.csv) | 768 | 单次轨迹、终态与相位平滑度 | `frame` `condition` `mode` `split` `drift_mm` `target` `choice` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` `clipped` `jerk` `cmd_jerk` |
| [scores.csv](../week16/scores.csv) | 12 | 按扰动和控制方式汇总 | `condition` `mode` `n` `correct` `seated` `within` `median_xy_mm` `mean_jerk` `ticks` `p50_ms` `p95_ms` `misses` |
| [ticks.csv](../week16/ticks.csv) | 12,288 | 一个水平搬运相位的配准与指令 | `frame` `condition` `mode` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` |

<a id="w17"></a>

## 第 17 周 · 三件工单与失败重规划

[本周报告](../week17/README.md) · [回到索引](#directory)

`grounding` 每行是一张板的一种颜色，`A–D` 是四个候选分数，`slot` 为独立最高分，`joint` 为联合分配，`truth` 为参考位置。`motion` 的键为 `frame, slot, scenario`，这里的 `slot` 是该物理分支执行的槽。`ticks` 用相同键加 `k` 展开航点。

`orders` 与 `events` 按 `frame, order, affected, policy, fault, method` 连接，每单从 `step=0` 开始。`prior` 是送入规划器的上一版记忆，`job, event` 指上一轮执行回执。`memory, plan` 是本轮输出，`feedback` 留给下一轮。`expected_*` 由评分端提供。`binding` 记录槽位确定方式。在线单例 `live_ticks` 只给 `fault, step, k`，适用于同一目录的对应单例，`recheck/` 单独处理。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [events.csv](../week17/events.csv) | 3,452 | 一次派工及反馈 | `frame` `order` `affected` `policy` `fault` `method` `step` `prior` `job` `event` `memory` `expected_memory` `plan` `expected_plan` `action` `correct` `slot` `truth` `binding` `scenario` `outcome` `within` `feedback` |
| [grounding.csv](../week17/grounding.csv) | 64 | 一次颜色绑定的原始四分数 | `frame` `color` `slot` `joint` `truth` `A` `B` `C` `D` |
| [live.csv](../week17/live.csv) | 18 | 单机在线解码与执行记录 | `frame` `order` `affected` `policy` `fault` `method` `step` `prior` `job` `event` `memory` `expected_memory` `plan` `expected_plan` `action` `correct` `slot` `truth` `binding` `scenario` `outcome` `within` `feedback` `plan_ms` |
| [live_ticks.csv](../week17/live_ticks.csv) | 208 | 相应单机放置轨迹的一个周期 | `fault` `step` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` |
| [motion.csv](../week17/motion.csv) | 192 | 可被多个工单复用的物理结果 | `frame` `slot` `scenario` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` `clipped` `jerk` `cmd_jerk` |
| [orders.csv](../week17/orders.csv) | 800 | 一张完整调度工单的结局 | `frame` `order` `affected` `policy` `fault` `method` `status` `steps` `completed` `injected` `accepted` `complete` `success` `proper_stop` `wrong_slot` `attempts` `protocol` |
| [recheck/live.csv](../week17/recheck/live.csv) | 5 | 重试复核 · 单机在线解码与执行记录 | `frame` `order` `affected` `policy` `fault` `method` `step` `prior` `job` `event` `memory` `expected_memory` `plan` `expected_plan` `action` `correct` `slot` `truth` `binding` `scenario` `outcome` `within` `feedback` `plan_ms` |
| [recheck/live_ticks.csv](../week17/recheck/live_ticks.csv) | 64 | 重试复核 · 相应单机放置轨迹的一个周期 | `fault` `step` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` |
| [scores.csv](../week17/scores.csv) | 25 | 按模型和故障类型统计 | `method` `fault` `n` `injected` `complete` `success` `proper_stop` `protocol` `wrong_slot` `attempts` `duplicates` `mean_steps` |
| [ticks.csv](../week17/ticks.csv) | 3,072 | 指定物理分支的一个航点 | `frame` `slot` `scenario` `k` `choice` `dx_px` `dy_px` `accepted` `ms` `cmd_x` `cmd_y` `cmd_yaw` |
| [training.csv](../week17/training.csv) | 12 | 记忆与计划训练的验证点 | `epoch` `loss` `val_loss` `val_exact` `seconds` |

### 配置、日志与模型文件

- [planner/adapter_config.json](../week17/planner/adapter_config.json)　PEFT 配置与基座标识，部分键为 `base_model_name_or_path` `revision` `r` `lora_alpha` `target_modules` `lora_dropout`
- [planner/adapter_model.safetensors](../week17/planner/adapter_model.safetensors)　120 个张量，共 460,800 个元素。60 × float32 (8, 576) · 30 × float32 (576, 8) · 30 × float32 (192, 8)。[查看模型卡](../week17/planner/README.md)
- [runtime.json](../week17/runtime.json)　训练配置、运行设备与相应记录，顶层键为 `seed` `selected` `train` `val` `revision` `gpu` `parameters`

<a id="w18"></a>

## 第 18 周 · VLA 即时反应与主动请求

[本周报告](../week18/README.md) · [回到索引](#directory)

输入消融按 `seed, scene, instruction, mode` 联表。`instruction` 表示指定绕行侧，1 为基座侧、2 为外侧。`skill=0` 为抓取检查。`k=-1` 标记提起后的检查，搬运进度为 0–31。暂停推进或重试时，同一进度可能出现多行，应保留文件顺序。`seen_y, span` 是视觉估计，`jaw_mm` 是指距特征。

`stress` 与 `brake` 在同一目录按 `seed, onset` 配对，`onset` 以 100 ms 周期计。`holdout/` 中的 `speed` 以每周期毫米计，`crossing` 为横穿时刻。完整工单另按 `frame, seed, scene, policy, brake` 连接 `orders, events, live_ticks`，周期还要匹配 `step`。`choice=retry` 是本地重抓，`transfer=ask_reject` 才触发任务级退回。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [brake.csv](../week18/brake.csv) | 48 | 启用纵向暂停的时刻扫描 | `seed` `onset` `first_x` `pauses` `status` `missed` `retries` `contact` `held` `error_mm` `side` `delivered` |
| [events.csv](../week18/events.csv) | 124 | 工单的一轮高层计划、搬运及质检 | `frame` `seed` `scene` `policy` `brake` `step` `job` `event` `memory` `plan` `ms` `action` `skill` `transfer` `feedback` `slot` `truth` `outcome` `within` `grip_z_mm` `hold_ms` |
| [holdout/brake.csv](../week18/holdout/brake.csv) | 48 | 留出组 · 启用纵向暂停的时刻扫描 | `seed` `onset` `first_x` `pauses` `speed` `crossing` `status` `missed` `retries` `contact` `held` `error_mm` `side` `delivered` |
| [holdout/stress.csv](../week18/holdout/stress.csv) | 48 | 留出组 · 关闭纵向暂停的时刻扫描 | `seed` `onset` `first_x` `pauses` `speed` `crossing` `status` `missed` `retries` `contact` `held` `error_mm` `side` `delivered` |
| [live_ticks.csv](../week18/live_ticks.csv) | 2,560 | 一轮派工内的快层状态和动作 | `frame` `seed` `scene` `policy` `brake` `step` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [orders.csv](../week18/orders.csv) | 28 | 完整在线工单的结局 | `frame` `seed` `scene` `policy` `brake` `order` `completed` `status` `success` `requests` `retries` |
| [runs.csv](../week18/runs.csv) | 264 | 传感输入消融下的搬运结果 | `seed` `scene` `instruction` `mode` `status` `missed` `retries` `contact` `held` `error_mm` `side` `delivered` |
| [scores.csv](../week18/scores.csv) | 18 | 搬运是否交付或正确请求 | `scene` `mode` `n` `passed` `delivered` `contacts` `retries` `asks` `frames` `p95_ms` `overruns` |
| [stress.csv](../week18/stress.csv) | 48 | 关闭纵向暂停的时刻扫描 | `seed` `onset` `first_x` `pauses` `status` `missed` `retries` `contact` `held` `error_mm` `side` `delivered` |
| [ticks.csv](../week18/ticks.csv) | 6,709 | 真实观测上的一次快层推理 | `seed` `scene` `instruction` `mode` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [training.csv](../week18/training.csv) | 30 | 合成特征训练的验证分类结果 | `epoch` `val_loss` `val_accuracy` |

### 数组与检查点

[policy.npz](../week18/policy.npz)　每份含 9 个数组，合计 16,255 个元素。`skill.weight` float32 (3, 8) · `net.0.weight` float32 (96, 19) · `net.0.bias` float32 (96,) · `net.2.weight` float32 (96, 96) · `net.2.bias` float32 (96,) · `net.4.weight` float32 (48, 96) · `net.4.bias` float32 (48,) · `net.6.weight` float32 (7, 48) · `net.6.bias` float32 (7,)。

### 图像、视频与几何文件

- [cross.mp4](../week18/cross.mp4)　797,942 字节
- [example.png](../week18/example.png)　130,135 字节

<a id="w19"></a>

## 第 19 周 · GPT-6.3 Astra 与本地 VLA

[本周报告](../week19/README.md) · [回到索引](#directory)

主目录和 `timed/` 各有独立的 `design.json` 和 `rgb/`。`frame` 是各自 `cases` 数组的零基索引，对应补零文件名 `rgb/NN.png`。`seed` 是该单场景的随机种子，整个批次还有外层种子。图像摘要针对解码后的 320 × 320 RGB 像素字节。直接散列 PNG 文件得到的是另一种摘要。

`smol, joint, astra` 各有自己的工单、事件和周期。跨方法按 `frame` 比结果，方法内部按 `frame, step` 查派工，周期表再按行序和 `k` 看反应。`shifts` 是计划安排的第二项移板次数，`shifted` 是该轮是否实际移板。`event` 代表输入，`feedback` 代表新产生的回执。批量会话事件中 `ms` 留空，计时单记录会话交互，`hold_ms` 只在存在待续状态时记录。

`transcript.jsonl` 每行保存一轮未结束工单的 `requests` 和合并的 `response`，并非一行一单。输入的 `id` 是两位字符串，连接 CSV 时转整数。首轮包含颜色表，后续可沿用。`grounding` 按 `frame, color` 计首轮位置。`matched` 使用 Astra 走过的同一历史。`trials` 按 `method, frame` 汇总整单，`scores` 按 `method, condition` 再聚合。累计行 `all` 不参加分组求和。

| CSV 文件 | 行数 | 每行的内容 | 字段，按文件顺序 |
| --- | ---: | --- | --- |
| [astra/events.csv](../week19/astra/events.csv) | 302 | 会话 · 一次规划边界及实际反馈 | `frame` `seed` `scene` `policy` `brake` `step` `job` `event` `memory` `plan` `ms` `action` `skill` `transfer` `feedback` `slot` `truth` `outcome` `within` `grip_z_mm` `hold_ms` `shifted` `xy_mm` `yaw_deg` |
| [astra/orders.csv](../week19/astra/orders.csv) | 64 | 会话 · 一张工单的执行顺序与停止原因 | `frame` `seed` `scene` `policy` `brake` `order` `completed` `status` `success` `requests` `retries` `domain` `shifts` |
| [astra/ticks.csv](../week19/astra/ticks.csv) | 6,416 | 会话 · 一次搬运或抓取动作选择 | `frame` `seed` `scene` `policy` `brake` `step` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [grounding.csv](../week19/grounding.csv) | 256 | 首轮一个颜色的三组预测与真值 | `frame` `color` `truth` `smol` `joint` `astra` |
| [joint/events.csv](../week19/joint/events.csv) | 283 | 本地联合 · 一次规划边界及实际反馈 | `frame` `seed` `scene` `policy` `brake` `step` `job` `event` `memory` `plan` `ms` `action` `skill` `transfer` `feedback` `slot` `truth` `outcome` `within` `grip_z_mm` `hold_ms` `shifted` `xy_mm` `yaw_deg` |
| [joint/orders.csv](../week19/joint/orders.csv) | 64 | 本地联合 · 一张工单的执行顺序与停止原因 | `frame` `seed` `scene` `policy` `brake` `order` `completed` `status` `success` `requests` `retries` `domain` `shifts` |
| [joint/slots.csv](../week19/joint/slots.csv) | 256 | 本地联合 · 本地单色和联合选槽的结果 | `frame` `color` `raw` `joint` |
| [joint/ticks.csv](../week19/joint/ticks.csv) | 5,821 | 本地联合 · 一次搬运或抓取动作选择 | `frame` `seed` `scene` `policy` `brake` `step` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [matched.csv](../week19/matched.csv) | 302 | 同图、同状态、同回执下的两组计划 | `frame` `step` `prior` `job` `event` `ref_state` `ref_plan` `smol_state` `smol_plan` `astra_state` `astra_plan` |
| [scores.csv](../week19/scores.csv) | 27 | 按场景和方法汇总的分子与分母 | `method` `condition` `orders` `slots_correct` `boards_correct` `to_complete` `to_stop` `complete` `correct_stop` `decisions` `memory` `first` `plan` `placed` `wrong_slot` `qc_reject` `asks` `regrasp` |
| [smol/events.csv](../week19/smol/events.csv) | 287 | 本地基线 · 一次规划边界及实际反馈 | `frame` `seed` `scene` `policy` `brake` `step` `job` `event` `memory` `plan` `ms` `action` `skill` `transfer` `feedback` `slot` `truth` `outcome` `within` `grip_z_mm` `hold_ms` `shifted` `xy_mm` `yaw_deg` |
| [smol/orders.csv](../week19/smol/orders.csv) | 64 | 本地基线 · 一张工单的执行顺序与停止原因 | `frame` `seed` `scene` `policy` `brake` `order` `completed` `status` `success` `requests` `retries` `domain` `shifts` |
| [smol/slots.csv](../week19/smol/slots.csv) | 256 | 本地基线 · 本地单色和联合选槽的结果 | `frame` `color` `raw` `joint` |
| [smol/ticks.csv](../week19/smol/ticks.csv) | 5,953 | 本地基线 · 一次搬运或抓取动作选择 | `frame` `seed` `scene` `policy` `brake` `step` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [timed/astra/events.csv](../week19/timed/astra/events.csv) | 5 | 单独计时 · 一次规划边界及实际反馈 | `frame` `seed` `scene` `policy` `brake` `step` `job` `event` `memory` `plan` `ms` `action` `skill` `transfer` `feedback` `slot` `truth` `outcome` `within` `grip_z_mm` `hold_ms` `shifted` `xy_mm` `yaw_deg` |
| [timed/astra/orders.csv](../week19/timed/astra/orders.csv) | 1 | 单独计时 · 一张工单的执行顺序与停止原因 | `frame` `seed` `scene` `policy` `brake` `order` `completed` `status` `success` `requests` `retries` `domain` `shifts` |
| [timed/astra/ticks.csv](../week19/timed/astra/ticks.csv) | 100 | 单独计时 · 一次搬运或抓取动作选择 | `frame` `seed` `scene` `policy` `brake` `step` `k` `skill` `attempt` `x_mm` `y_mm` `jaw_mm` `seen_y` `span` `choice` `ms` |
| [trials.csv](../week19/trials.csv) | 192 | 按工单目标重新判分的记录 | `method` `frame` `condition` `domain` `target` `status` `complete` `correct_stop` `decisions` `memory` `first` `plan` `placed` `wrong_slot` `qc_reject` `asks` `regrasp` |

### 配置、日志与模型文件

- [astra/transcript.jsonl](../week19/astra/transcript.jsonl)　6 轮，共 302 个请求。每行包含 `requests` `response`
- [design.json](../week19/design.json)　生成种子、场景参数和图像摘要，顶层键为 `seed` `cases`
- [timed/astra/transcript.jsonl](../week19/timed/astra/transcript.jsonl)　5 轮，共 5 个请求。每行包含 `requests` `response` `response_ms`
- [timed/design.json](../week19/timed/design.json)　生成种子、场景参数和图像摘要，顶层键为 `seed` `cases`

### 按工单号查看图像

[批量工位目录](../week19/rgb/) · [独立计时图 00](../week19/timed/rgb/00.png)

下表按批量工单索引排列。每张图都使用独立编号，计时图 00 另存。若要把画面和颜色标签对齐，用同一批次的设计和首轮回答。

| 范围 | 图 1 | 图 2 | 图 3 | 图 4 | 图 5 | 图 6 | 图 7 | 图 8 |
|  --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00–07 | [00](../week19/rgb/00.png) | [01](../week19/rgb/01.png) | [02](../week19/rgb/02.png) | [03](../week19/rgb/03.png) | [04](../week19/rgb/04.png) | [05](../week19/rgb/05.png) | [06](../week19/rgb/06.png) | [07](../week19/rgb/07.png) |
| 08–15 | [08](../week19/rgb/08.png) | [09](../week19/rgb/09.png) | [10](../week19/rgb/10.png) | [11](../week19/rgb/11.png) | [12](../week19/rgb/12.png) | [13](../week19/rgb/13.png) | [14](../week19/rgb/14.png) | [15](../week19/rgb/15.png) |
| 16–23 | [16](../week19/rgb/16.png) | [17](../week19/rgb/17.png) | [18](../week19/rgb/18.png) | [19](../week19/rgb/19.png) | [20](../week19/rgb/20.png) | [21](../week19/rgb/21.png) | [22](../week19/rgb/22.png) | [23](../week19/rgb/23.png) |
| 24–31 | [24](../week19/rgb/24.png) | [25](../week19/rgb/25.png) | [26](../week19/rgb/26.png) | [27](../week19/rgb/27.png) | [28](../week19/rgb/28.png) | [29](../week19/rgb/29.png) | [30](../week19/rgb/30.png) | [31](../week19/rgb/31.png) |
| 32–39 | [32](../week19/rgb/32.png) | [33](../week19/rgb/33.png) | [34](../week19/rgb/34.png) | [35](../week19/rgb/35.png) | [36](../week19/rgb/36.png) | [37](../week19/rgb/37.png) | [38](../week19/rgb/38.png) | [39](../week19/rgb/39.png) |
| 40–47 | [40](../week19/rgb/40.png) | [41](../week19/rgb/41.png) | [42](../week19/rgb/42.png) | [43](../week19/rgb/43.png) | [44](../week19/rgb/44.png) | [45](../week19/rgb/45.png) | [46](../week19/rgb/46.png) | [47](../week19/rgb/47.png) |
| 48–55 | [48](../week19/rgb/48.png) | [49](../week19/rgb/49.png) | [50](../week19/rgb/50.png) | [51](../week19/rgb/51.png) | [52](../week19/rgb/52.png) | [53](../week19/rgb/53.png) | [54](../week19/rgb/54.png) | [55](../week19/rgb/55.png) |
| 56–63 | [56](../week19/rgb/56.png) | [57](../week19/rgb/57.png) | [58](../week19/rgb/58.png) | [59](../week19/rgb/59.png) | [60](../week19/rgb/60.png) | [61](../week19/rgb/61.png) | [62](../week19/rgb/62.png) | [63](../week19/rgb/63.png) |
