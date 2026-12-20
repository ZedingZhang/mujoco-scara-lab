# 实验文件与字段字典

[项目首页](../README.md) · [运行手册](setup.md) · [判分与统计](metrics.md) · [模块依赖](architecture.md)

这份索引对应仓库发布的快照。CSV 行数不含表头，逐帧观测、轨迹、分组汇总和多种策略的重复计数都有各自的粒度。读表先看实验页中分母的定义，再用下列字段定位原始行。重跑会使部分计时、日志行数或选中的权重变化。

[第 1 周](#w1) · [第 2 周](#w2) · [第 3 周](#w3) · [第 4 周](#w4) · [第 5 周](#w5) · [第 6 周](#w6) · [第 7 周](#w7) · [第 8 周](#w8) · [第 9 周](#w9) · [第 10 周](#w10) · [第 11 周](#w11) · [第 12 周](#w12) · [第 13 周](#w13) · [第 14 周](#w14) · [第 15 周](#w15)

## 如何取出一行和一条轨迹

在仓库根目录运行。第十五周的 `id` 直接索引预测航点和物理回放，`slot` 是评分标签，`choice` 是模型选中的位置。第 0 个实测点记录搬运前的位置，预测序列从第 1 个航点开始。

```python
import csv
import numpy as np

with open("week15/runs.csv", encoding="utf-8") as f:
    row = next(r for r in csv.DictReader(f)
               if r["method"] == "flow" and r["frame"] == "473" and r["slot"] == "1")
i = int(row["id"])
with np.load("week15/plans.npz", allow_pickle=False) as plans:
    print("prediction", i, plans["path"][i].shape, plans["path"][i, -1])
with np.load("week15/tracks.npz", allow_pickle=False) as tracks:
    print("measured XY", tracks["xy_mm"][i].shape)
print(row["outcome"], row["xy_mm"], row["yaw_deg"])
```

表中的数组形状沿用 NumPy 轴顺序。大型网络权重只列张量数和示例键，完整键可用 `np.load(path, allow_pickle=False).files` 查看。模型文件与输入数据分开保存。`mean` 为均值、`median` 为中位数、`p95` 为第 95 百分位，百分数列不一定都带 `pct`，以对应实验脚本为准。

<a id="w1"></a>

## 第 1 周 · 接触步长与五个翻转工况

[第 1 周 · 接触步长与五个翻转工况](../week1/README.md)　·　按 `flare_mm, mode, offset_mm, dt_ms` 定位工况，再区分高度、分支时刻与分支动作。根目录三张表各对应一档步长。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [baseline.csv](../baseline.csv) | 189 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [fine.csv](../fine.csv) | 189 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [quarter.csv](../quarter.csv) | 189 | `dt_ms` `flare_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [branches.csv](../week1/branches.csv) | 150 | `mode` `offset_mm` `flare_mm` `dt_ms` `fork_ms` `new_dt_ms` `mu` `original` `outcome` `final_z_mm` `final_angle_deg` `end_pads_N` `end_east_N` `end_west_N` `end_table_N` |
| [events.csv](../week1/events.csv) | 15 | `mode` `offset_mm` `flare_mm` `dt_ms` `release_error_mm` `pads_off_ms` `first_rail_ms` `first_table_ms` `last_rail_before_350_ms` `edge_at_last_load_mm` `below_8_ms` `peak_abs_angle_deg` `outcome` `final_z_mm` `final_angle_deg` `end_pads_N` `end_east_N` `end_west_N` `end_table_N` |
| [runs.csv](../week1/runs.csv) | 55 | `mode` `offset_mm` `flare_mm` `dt_ms` `release_z_cmd_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [traces.csv](../week1/traces.csv) | 12,250 | `mode` `offset_mm` `flare_mm` `dt_ms` `ms` `x_mm` `z_mm` `high_edge_mm` `angle_deg` `vx_mm_s` `vz_mm_s` `omega_y_rad_s` `pads_N` `east_N` `west_N` `table_N` |

- [branches.png](../week1/branches.png)　244,514 字节
- [contact.png](../week1/contact.png)　201,743 字节

<a id="w2"></a>

## 第 2 周 · 夹具几何、摩擦与资产校验

[第 2 周 · 夹具几何、摩擦与资产校验](../week2/README.md)　·　固定几何、两处摩擦、偏移、高度和积分步长后配对。`ranking` 是排序表，`diagnostic` 是反例。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [assets.csv](../week2/assets.csv) | 131 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `status` `table` `pad_l` `pad_r` `east` `west` |
| [diagnostic.csv](../week2/diagnostic.csv) | 6 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` `x_mm` `z_mm` `high_edge_mm` `angle_deg` `vx_mm_s` `vz_mm_s` `omega_y_rad_s` `pads_N` `east_N` `west_N` `table_N` |
| [faults.csv](../week2/faults.csv) | 8 | `injected` `detected` |
| [friction.csv](../week2/friction.csv) | 360 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [ranking.csv](../week2/ranking.csv) | 37 | `flare_mm` `knee_mm` `ok_mu_0.3` `ok_mu_0.5` `ok_mu_0.7` `worst_ok` `total_ok` |
| [screen.csv](../week2/screen.csv) | 2,331 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |
| [validation.csv](../week2/validation.csv) | 480 | `flare_mm` `knee_mm` `rail_mu` `table_mu` `dt_ms` `release_z_mm` `mode` `offset_mm` `aim_error_mm` `release_error_mm` `final_z_mm` `outcome` |

- [baseline.stl](../week2/baseline.stl)　5,641 字节
- [geometry.png](../week2/geometry.png)　217,572 字节
- [selected.stl](../week2/selected.stl)　5,637 字节
- [validation.png](../week2/validation.png)　238,603 字节

<a id="w3"></a>

## 第 3 周 · 动态夹具与释放前复查

[第 3 周 · 动态夹具与释放前复查](../week3/README.md)　·　`case, policy` 连接结果与实际读取的观测。`early/late/after` 为三段增量，`recovery` 表示进入恢复。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [observations.csv](../week3/observations.csv) | 4,137 | `case` `policy` `time_s` `green_px` `orange_px` `marker_mm` `part_mm` `action` `target_mm` |
| [runs.csv](../week3/runs.csv) | 1,728 | `case` `suite` `start` `early` `late` `bias` `occlusion` `after` `scale` `policy` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |

- [feedback.png](../week3/feedback.png)　174,215 字节
- [performance.png](../week3/performance.png)　342,590 字节
- [recovery.mp4](../week3/recovery.mp4)　1,230,586 字节

<a id="w4"></a>

## 第 4 周 · 从几何专家到单轴 CNN

[第 4 周 · 从几何专家到单轴 CNN](../week4/README.md)　·　训练按轨迹划分，先找轨迹再查可见帧。保留 `stress_` 前缀区分新脚本。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [actions.csv](../week4/actions.csv) | 3,348 | `case` `domain` `method` `time_s` `residual_mm` `confidence` `action` `target_mm` |
| [episodes.csv](../week4/episodes.csv) | 1,400 | `episode` `split` `start` `early` `late` `bias` `occlusion` `after` `scale` `policy` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [labels.csv](../week4/labels.csv) | 4,076 | `frame` `episode` `split` `time_s` `green_px` `orange_px` `marker_mm` `part_mm` `action` `target_mm` `valid` `residual_mm` |
| [rollouts.csv](../week4/rollouts.csv) | 1,200 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [scores.csv](../week4/scores.csv) | 20 | `domain` `method` `attempts` `ok` `unseated` `reject` `miss` `slip` `success_pct` `release_mae_mm` |
| [stress_actions.csv](../week4/stress_actions.csv) | 738 | `case` `domain` `method` `time_s` `residual_mm` `confidence` `action` `target_mm` |
| [stress_rollouts.csv](../week4/stress_rollouts.csv) | 300 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [stress_scores.csv](../week4/stress_scores.csv) | 5 | `domain` `method` `attempts` `ok` `unseated` `reject` `miss` `slip` `success_pct` `release_mae_mm` |
| [training.csv](../week4/training.csv) | 240 | `variant` `seed` `epoch` `train_loss` `dev_loss` `dev_mae_mm` `dev_p95_mm` `dev_wrong_visibility` |

- [aug.npz](../week4/aug.npz)　`scale` float32 (2,) · `columns` float32 (64,) · `features.0.weight` float32 (12, 3, 3, 3) · `features.0.bias` float32 (12,) · `features.2.weight` float32 (16, 12, 3, 3) · `features.2.bias` float32 (16,) · `features.4.weight` float32 (16, 16, 1, 1) · `features.4.bias` float32 (16,) · `features.6.weight` float32 (3, 16, 1, 1) · `features.6.bias` float32 (3,)
- [expert.npz](../week4/expert.npz)　`rgb` uint8 (4076, 48, 64, 3)
- [generalization.png](../week4/generalization.png)　321,715 字节
- [learning.png](../week4/learning.png)　171,860 字节
- [plain.npz](../week4/plain.npz)　`scale` float32 (2,) · `columns` float32 (64,) · `features.0.weight` float32 (12, 3, 3, 3) · `features.0.bias` float32 (12,) · `features.2.weight` float32 (16, 12, 3, 3) · `features.2.bias` float32 (16,) · `features.4.weight` float32 (16, 16, 1, 1) · `features.4.bias` float32 (16,) · `features.6.weight` float32 (3, 16, 1, 1) · `features.6.bias` float32 (3,)
- [stress.png](../week4/stress.png)　183,096 字节
- [training.json](../week4/training.json)　749 字节

<a id="w5"></a>

## 第 5 周 · 置信度融合与相机旋转

[第 5 周 · 置信度融合与相机旋转](../week5/README.md)　·　校准表以 `cal_` 开头，旋转追加实验以 `roll_` 开头。按条件、脚本、策略、时刻查每路估计。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [cal_frames.csv](../week5/cal_frames.csv) | 707 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` |
| [cal_runs.csv](../week5/cal_runs.csv) | 240 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [frames.csv](../week5/frames.csv) | 3,656 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` |
| [paired.csv](../week5/paired.csv) | 15 | `domain` `baseline` `wins` `losses` `delta_pp` `lo` `hi` |
| [roll_frames.csv](../week5/roll_frames.csv) | 1,840 | `case` `domain` `method` `geo` `cnn` `visible` `green` `orange` `spread` `instability` `geo_bin` `cnn_bin` `route` `time_s` `residual_mm` `confidence` `truth_mm` `action` `target_mm` `angle_deg` |
| [roll_runs.csv](../week5/roll_runs.csv) | 640 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [roll_scores.csv](../week5/roll_scores.csv) | 12 | `domain` `method` `trials` `ok` `reject` `unseated` `miss` `slip` `pct` `releases` `mae_mm` `p95_mm` `over_1mm` `common` `common_mae_mm` `used` `within_1mm` `geo` `cnn` `blend` `wait` |
| [runs.csv](../week5/runs.csv) | 1,280 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `green` `light` `red_gain` `blue_gain` `blur` `noise` `dx` `dy` `spot` `roll` `initial_mm` `final_cmd_mm` `recovery` `sim_s` `release_error_mm` `final_z_mm` `outcome` |
| [scores.csv](../week5/scores.csv) | 20 | `domain` `method` `trials` `ok` `reject` `unseated` `miss` `slip` `pct` `releases` `mae_mm` `p95_mm` `over_1mm` `common` `common_mae_mm` `used` `within_1mm` `geo` `cnn` `blend` `wait` |
| [thresholds.csv](../week5/thresholds.csv) | 8 | `threshold` `total` `used` `good` `precision` |

- [confidence.json](../week5/confidence.json)　1,005 字节
- [overview.png](../week5/overview.png)　717,333 字节
- [rotation.png](../week5/rotation.png)　182,013 字节

<a id="w6"></a>

## 第 6 周 · 接触探测与残差 PPO

[第 6 周 · 接触探测与残差 PPO](../week6/README.md)　·　以 `case, domain, method` 关联接触和主结果，重复训练还要匹配种子。主目录为 601。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [611/dev.csv](../week6/611/dev.csv) | 9 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [611/train.csv](../week6/611/train.csv) | 80 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |
| [621/dev.csv](../week6/621/dev.csv) | 9 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [621/train.csv](../week6/621/train.csv) | 80 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |
| [contacts.csv](../week6/contacts.csv) | 1,925 | `case` `domain` `method` `stage` `left_N` `right_N` `z_mm` `active` `request_mm` `dx_mm` `before_mm` `after_mm` |
| [dev.csv](../week6/dev.csv) | 9 | `update` `reward` `ok` `within` `mae_mm` `transitions` |
| [paired.csv](../week6/paired.csv) | 4 | `baseline` `wins` `losses` `gain_pp` `lo` `hi` |
| [runs.csv](../week6/runs.csv) | 1,600 | `case` `domain` `occlusion` `after_mm` `rail_mu` `noise_N` `visual_cmd_mm` `method` `outcome` `initial_error_mm` `release_error_mm` `final_cmd_mm` `final_z_mm` `probes` `moves` `peak_N` `sim_s` |
| [scores.csv](../week6/scores.csv) | 30 | `domain` `method` `attempts` `ok` `reject` `slip` `unseated` `success_pct` `releases` `within` `mae_mm` `p95_mm` `avg_s` `max_load_N` |
| [seed_runs.csv](../week6/seed_runs.csv) | 960 | `case` `domain` `occlusion` `after_mm` `rail_mu` `noise_N` `visual_cmd_mm` `method` `outcome` `initial_error_mm` `release_error_mm` `final_cmd_mm` `final_z_mm` `probes` `moves` `peak_N` `sim_s` |
| [seed_scores.csv](../week6/seed_scores.csv) | 18 | `domain` `method` `attempts` `ok` `reject` `slip` `unseated` `success_pct` `releases` `within` `mae_mm` `p95_mm` `avg_s` `max_load_N` |
| [train.csv](../week6/train.csv) | 80 | `update` `reward` `ok` `within` `mae_mm` `transitions` `entropy` `critic_mse` |

- [611/actor.npz](../week6/611/actor.npz)　`0.weight` float32 (32, 6) · `0.bias` float32 (32,) · `2.weight` float32 (32, 32) · `2.bias` float32 (32,) · `4.weight` float32 (9, 32) · `4.bias` float32 (9,)
- [611/training.json](../week6/611/training.json)　282 字节
- [621/actor.npz](../week6/621/actor.npz)　`0.weight` float32 (32, 6) · `0.bias` float32 (32,) · `2.weight` float32 (32, 32) · `2.bias` float32 (32,) · `4.weight` float32 (9, 32) · `4.bias` float32 (9,)
- [621/training.json](../week6/621/training.json)　283 字节
- [actor.npz](../week6/actor.npz)　`0.weight` float32 (32, 6) · `0.bias` float32 (32,) · `2.weight` float32 (32, 32) · `2.bias` float32 (32,) · `4.weight` float32 (9, 32) · `4.bias` float32 (9,)
- [assembly.png](../week6/assembly.png)　272,196 字节
- [learning.png](../week6/learning.png)　214,517 字节
- [touch.mp4](../week6/touch.mp4)　772,426 字节
- [training.json](../week6/training.json)　283 字节

<a id="w7"></a>

## 第 7 周 · ROS 2 跨进程控制与延迟

[第 7 周 · ROS 2 跨进程控制与延迟](../week7/README.md)　·　`local_` 是使用实测 P95 预算的追加组。区分单条请求、回合和聚合延迟。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [latency.csv](../week7/latency.csv) | 6 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [local_latency.csv](../week7/local_latency.csv) | 6 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [local_runs.csv](../week7/local_runs.csv) | 288 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `delay_ms` `pixel_sd` `load_sd` `z_sd` `mass_ratio` `gain_ratio` `rail_mu` `last_rgb_s` `vision_action` `last_est_mm` `last_truth_mm` `visual_cmd_mm` `initial_error_mm` `outcome` `release_error_mm` `sim_s` `moves` `probes` `final_z_mm` `probe_ms` |
| [local_scores.csv](../week7/local_scores.csv) | 12 | `domain` `method` `n` `ok` `reject` `unseated` `slip` `miss` `success_pct` `released` `within` `mae_mm` `p95_mm` `avg_s` |
| [local_timing.csv](../week7/local_timing.csv) | 727 | `case` `domain` `stream` `stage` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |
| [runs.csv](../week7/runs.csv) | 864 | `case` `domain` `method` `start` `early` `late` `bias` `occlusion` `after` `scale` `seed` `delay_ms` `pixel_sd` `load_sd` `z_sd` `mass_ratio` `gain_ratio` `rail_mu` `last_rgb_s` `vision_action` `last_est_mm` `last_truth_mm` `visual_cmd_mm` `initial_error_mm` `outcome` `release_error_mm` `sim_s` `moves` `probes` `final_z_mm` |
| [scores.csv](../week7/scores.csv) | 28 | `domain` `method` `n` `ok` `reject` `unseated` `slip` `miss` `success_pct` `released` `within` `mae_mm` `p95_mm` `avg_s` |
| [timing.csv](../week7/timing.csv) | 2,168 | `case` `domain` `stream` `stage` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |

- [latency.png](../week7/latency.png)　241,741 字节
- [local_runtime.json](../week7/local_runtime.json)　527 字节
- [robustness.png](../week7/robustness.png)　223,269 字节
- [runtime.json](../week7/runtime.json)　529 字节

<a id="w8"></a>

## 第 8 周 · SO-101 迁移与关节审计

[第 8 周 · SO-101 迁移与关节审计](../week8/README.md)　·　区分平台和方法。`first_` 保留首次通信记录，`joints` 是单例审计。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [camera.csv](../week8/camera.csv) | 168 | `case` `mode` `method` `outcome` `initial_error_mm` `release_error_mm` `sim_s` `probes` `moves` `camera_shift_mm` `peak_N` |
| [first_latency.csv](../week8/first_latency.csv) | 6 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [first_timing.csv](../week8/first_timing.csv) | 792 | `robot` `case` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |
| [jaw.csv](../week8/jaw.csv) | 25 | `width_mm` `offset_ticks` `cmd_rad` `carried` `x_mm` `z_mm` |
| [joints.csv](../week8/joints.csv) | 621 | `sim_s` `cmd_shoulder_pan` `cmd_shoulder_lift` `cmd_elbow_flex` `cmd_wrist_flex` `cmd_wrist_roll` `cmd_gripper` `enc_shoulder_pan` `enc_shoulder_lift` `enc_elbow_flex` `enc_wrist_flex` `enc_wrist_roll` `enc_gripper` |
| [latency.csv](../week8/latency.csv) | 6 | `sensor` `metric` `n` `p50` `p95` `p99` `peak` |
| [probes.csv](../week8/probes.csv) | 324 | `case` `method` `stage` `left_N` `right_N` `input_l` `input_r` `encoder_z_mm` `dx_mm` `peak_N` |
| [runs.csv](../week8/runs.csv) | 294 | `robot` `case` `early` `late` `after` `method` `outcome` `initial_error_mm` `release_error_mm` `sim_s` `probes` `moves` `peak_N` `camera_shift_mm` |
| [scores.csv](../week8/scores.csv) | 7 | `robot` `method` `n` `ok` `reject` `released` `within` `mae_mm` `avg_s` `p95_peak_N` `worst_N` |
| [timing.csv](../week8/timing.csv) | 792 | `robot` `case` `sensor` `dx_mm` `confidence` `policy_ms` `rtt_ms` |

- [calibration.png](../week8/calibration.png)　172,433 字节
- [cell.png](../week8/cell.png)　392,019 字节
- [dryrun.json](../week8/dryrun.json)　457 字节
- [sha256.txt](../week8/sha256.txt)　2,019 字节
- [so101.mp4](../week8/so101.mp4)　2,543,974 字节
- [transfer.png](../week8/transfer.png)　254,137 字节

<a id="w9"></a>

## 第 9 周 · 平面位姿与偏航角纠偏

[第 9 周 · 平面位姿与偏航角纠偏](../week9/README.md)　·　主表按平台、条件、工况、策略分组。大角度扫描和留出复测各有独立表。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [heldout.csv](../week9/heldout.csv) | 144 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `extra_x` `extra_y` `extra_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |
| [runs.csv](../week9/runs.csv) | 1,280 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |
| [scores.csv](../week9/scores.csv) | 50 | `robot` `domain` `method` `n` `ok` `success_pct` `reject` `slip` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `avg_s` |
| [yaw.csv](../week9/yaw.csv) | 300 | `mu` `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` |

- [boundary.png](../week9/boundary.png)　222,919 字节
- [performance.png](../week9/performance.png)　287,579 字节
- [placement.png](../week9/placement.png)　694,612 字节
- [pose.mp4](../week9/pose.mp4)　2,425,365 字节

<a id="w10"></a>

## 第 10 周 · 无标记三自由度模仿学习

[第 10 周 · 无标记三自由度模仿学习](../week10/README.md)　·　`labels` 与示范数组对应。`heldout_` 是轮廓失败回退实验。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [heldout_runs.csv](../week10/heldout_runs.csv) | 288 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `routes` |
| [heldout_scores.csv](../week10/heldout_scores.csv) | 30 | `robot` `domain` `method` `n` `ok` `success_pct` `released` `reject` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [labels.csv](../week10/labels.csv) | 4,608 | `frame` `episode` `split` `stage` `label_x` `label_y` `label_yaw` `cmd_x` `cmd_y` `cmd_yaw` |
| [runs.csv](../week10/runs.csv) | 960 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` |
| [scores.csv](../week10/scores.csv) | 50 | `robot` `domain` `method` `n` `ok` `success_pct` `released` `reject` `within` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [training.csv](../week10/training.csv) | 195 | `variant` `epoch` `train_loss` `val_loss` `xy_mm` `yaw_deg` `high_xy_mm` `low_xy_mm` `high_yaw_deg` `low_yaw_deg` |

- [aug.npz](../week10/aug.npz)　28 个数组，首键 `encoder.0.weight`
- [demos.npz](../week10/demos.npz)　`rgb` uint8 (4608, 112, 112, 3)
- [learning.png](../week10/learning.png)　373,463 字节
- [mask.npz](../week10/mask.npz)　28 个数组，首键 `encoder.0.weight`
- [placement.png](../week10/placement.png)　692,581 字节
- [plain.npz](../week10/plain.npz)　28 个数组，首键 `encoder.0.weight`
- [pose.mp4](../week10/pose.mp4)　3,132,745 字节
- [results.png](../week10/results.png)　291,290 字节
- [training.json](../week10/training.json)　1,465 字节

<a id="w11"></a>

## 第 11 周 · 小样本迁移与原平台遗忘

[第 11 周 · 小样本迁移与原平台遗忘](../week11/README.md)　·　示范池、预算和微调方法共同标识一个权重。对比逐例结果时保留平台和测试脚本号。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [by_pool.csv](../week11/by_pool.csv) | 370 | `robot` `domain` `method` `budget` `pool` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [color_pairs.csv](../week11/color_pairs.csv) | 24 | `robot` `method` `region` `n` `original_ok` `changed_ok` `lost` `gained` |
| [heldout_by_pool.csv](../week11/heldout_by_pool.csv) | 40 | `robot` `domain` `method` `budget` `pool` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` |
| [heldout_runs.csv](../week11/heldout_runs.csv) | 960 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `budget` `pool` |
| [heldout_scores.csv](../week11/heldout_scores.csv) | 16 | `robot` `domain` `method` `budget` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `min_pct` `max_pct` |
| [labels.csv](../week11/labels.csv) | 1,200 | `frame` `episode` `split` `stage` `label_x` `label_y` `label_yaw` `cmd_x` `cmd_y` `cmd_yaw` `pool` `index` |
| [runs.csv](../week11/runs.csv) | 3,552 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `high_x` `high_y` `high_yaw` `low_x` `low_y` `low_yaw` `command_x` `command_y` `command_yaw` `before_xy_mm` `before_yaw_deg` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `sim_s` `mu` `green` `budget` `pool` |
| [scores.csv](../week11/scores.csv) | 130 | `robot` `domain` `method` `budget` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `min_pct` `max_pct` |
| [training.csv](../week11/training.csv) | 216 | `method` `budget` `pool` `step` `loss` `train_xy_mm` `train_yaw_deg` `scara_val_xy_mm` `scara_val_yaw_deg` |
| [weights.csv](../week11/weights.csv) | 36 | `method` `budget` `pool` `trainable` `seconds` `sha256` |

- [accuracy.png](../week11/accuracy.png)　224,993 字节
- [domains.png](../week11/domains.png)　313,605 字节
- [placement.png](../week11/placement.png)　441,856 字节
- [pose.mp4](../week11/pose.mp4)　3,130,063 字节
- [runtime.json](../week11/runtime.json)　465 字节
- [so101.npz](../week11/so101.npz)　`rgb` uint8 (1200, 112, 112, 3)
- [transfer.png](../week11/transfer.png)　196,040 字节
- [36 组迁移权重](../week11/weights)　命名为 `方法_预算_示范池.npz`，具体选择与训练轮次见 [weights.csv](../week11/weights.csv)。

<a id="w12"></a>

## 第 12 周 · 主动感知、复查与 DAgger

[第 12 周 · 主动感知、复查与 DAgger](../week12/README.md)　·　有 `test_` 前缀的是冻结方案后的复测。一次尝试可有多次复查，一次复查可使用多帧。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [checks.csv](../week12/checks.csv) | 3,554 | `robot` `case` `domain` `method` `check` `frames` `moved` `flagged` `est_x` `est_y` `est_yaw` `sd_x` `sd_y` `sd_yaw` `before_mm` `before_deg` `error_mm` `error_deg` |
| [effects.csv](../week12/effects.csv) | 24 | `robot` `domain` `baseline` `method` `scripts` `gained` `lost` `pp` `lo` `hi` |
| [risk.csv](../week12/risk.csv) | 8 | `robot` `domain` `flag` `n` `misses` `miss_pct` |
| [round1.csv](../week12/round1.csv) | 768 | `robot` `round` `case` `stage` `cnn_x` `cnn_y` `cnn_yaw` `geom_x` `geom_y` `geom_yaw` `slot_x` `slot_y` `slot_yaw` `cmd_x` `cmd_y` `cmd_yaw` `have_slot` `have_part` `so101` `tilt` `expert_x` `expert_y` `expert_yaw` `learner_x` `learner_y` `learner_yaw` |
| [round2.csv](../week12/round2.csv) | 768 | `robot` `round` `case` `stage` `cnn_x` `cnn_y` `cnn_yaw` `geom_x` `geom_y` `geom_yaw` `slot_x` `slot_y` `slot_yaw` `cmd_x` `cmd_y` `cmd_yaw` `have_slot` `have_part` `so101` `tilt` `expert_x` `expert_y` `expert_yaw` `learner_x` `learner_y` `learner_yaw` |
| [runs.csv](../week12/runs.csv) | 2,304 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `mu` `command_x` `command_y` `command_yaw` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `checks` `frames` `moves` `sim_s` |
| [scores.csv](../week12/scores.csv) | 128 | `robot` `domain` `method` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `mean_checks` `mean_frames` `mean_moves` `mean_sim_s` `n1` `n2` `n3` `both_and_ok` |
| [test_checks.csv](../week12/test_checks.csv) | 3,994 | `robot` `case` `domain` `method` `check` `frames` `moved` `flagged` `est_x` `est_y` `est_yaw` `sd_x` `sd_y` `sd_yaw` `before_mm` `before_deg` `error_mm` `error_deg` |
| [test_effects.csv](../week12/test_effects.csv) | 40 | `robot` `domain` `baseline` `method` `scripts` `gained` `lost` `pp` `lo` `hi` |
| [test_risk.csv](../week12/test_risk.csv) | 8 | `robot` `domain` `flag` `n` `misses` `miss_pct` |
| [test_runs.csv](../week12/test_runs.csv) | 2,592 | `robot` `case` `domain` `method` `initial_x` `initial_y` `initial_yaw` `drift_x` `drift_y` `drift_yaw` `image_x` `image_y` `roll_deg` `noise` `mu` `command_x` `command_y` `command_yaw` `dx_mm` `dy_mm` `xy_mm` `yaw_deg` `outcome` `checks` `frames` `moves` `sim_s` |
| [test_scores.csv](../week12/test_scores.csv) | 144 | `robot` `domain` `method` `n` `ok` `success_pct` `within` `within_pct` `mean_xy_mm` `mean_yaw_deg` `p95_xy_mm` `p95_yaw_deg` `mean_checks` `mean_frames` `mean_moves` `mean_sim_s` `n1` `n2` `n3` `both_and_ok` |

- [conditions.png](../week12/conditions.png)　271,210 字节
- [cost.png](../week12/cost.png)　248,951 字节
- [ensemble1.npz](../week12/ensemble1.npz)　`w0` float32 (5, 16, 48) · `b0` float32 (5, 1, 48) · `w1` float32 (5, 48, 32) · `b1` float32 (5, 1, 32) · `w2` float32 (5, 32, 3) · `b2` float32 (5, 1, 3)
- [ensemble2.npz](../week12/ensemble2.npz)　`w0` float32 (5, 16, 48) · `b0` float32 (5, 1, 48) · `w1` float32 (5, 48, 32) · `b1` float32 (5, 1, 32) · `w2` float32 (5, 32, 3) · `b2` float32 (5, 1, 3)
- [placement.png](../week12/placement.png)　699,593 字节
- [pose.mp4](../week12/pose.mp4)　6,274,948 字节
- [precision.png](../week12/precision.png)　337,741 字节
- [train1.json](../week12/train1.json)　982 字节
- [train2.json](../week12/train2.json)　1,057 字节

<a id="w13"></a>

## 第 13 周 · SmolVLM 与双语选槽

[第 13 周 · SmolVLM 与双语选槽](../week13/README.md)　·　单图对应多句指令。`frame` 定位画面，物理分支按画面和实际执行的槽复用。三个阶段的语言表要分别解读。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [bilingual.csv](../week13/bilingual.csv) | 5,376 | `robot` `scene` `frame` `split` `kind` `instruction` `target` `model` `action` `correct` `success` |
| [bilingual_labels.csv](../week13/bilingual_labels.csv) | 2,496 | `robot` `scene` `frame` `split` `kind` `instruction` `target` |
| [bilingual_scores.csv](../week13/bilingual_scores.csv) | 28 | `model` `robot` `kind` `n` `correct` `success` |
| [bilingual_training.csv](../week13/bilingual_training.csv) | 5 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |
| [contrast_labels.csv](../week13/contrast_labels.csv) | 1,248 | `robot` `scene` `frame` `split` `kind` `instruction` `target` |
| [contrast_training.csv](../week13/contrast_training.csv) | 5 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |
| [labels.csv](../week13/labels.csv) | 1,984 | `frame` `robot` `scene` `split` `group` `shift` `rep` `layout` `dx` `dy` `template` `instruction` `target` |
| [language.csv](../week13/language.csv) | 3,072 | `robot` `scene` `frame` `split` `kind` `instruction` `target` `model` `action` `correct` `success` |
| [language_scores.csv](../week13/language_scores.csv) | 16 | `model` `robot` `kind` `n` `correct` `success` |
| [physics.csv](../week13/physics.csv) | 384 | `robot` `scene` `split` `action` `error_mm` `held` `seated` `sim_s` |
| [predictions.csv](../week13/predictions.csv) | 5,760 | `robot` `scene` `frame` `template` `condition` `method` `instruction` `target` `action` `confidence` `correct` `seated` `success` |
| [scores.csv](../week13/scores.csv) | 50 | `robot` `condition` `method` `n` `correct` `accuracy` `success` `success_pct` `sets` `all_four` `all_four_pct` |
| [training.csv](../week13/training.csv) | 12 | `epoch` `loss` `val_loss` `val_accuracy` `seconds` |

- [actions.mp4](../week13/actions.mp4)　1,671,317 字节
- [actions.png](../week13/actions.png)　361,413 字节
- [adapter/adapter_config.json](../week13/adapter/adapter_config.json)　976 字节
- [adapter/adapter_model.safetensors](../week13/adapter/adapter_model.safetensors)　1,858,056 字节
- [bilingual/adapter_config.json](../week13/bilingual/adapter_config.json)　976 字节
- [bilingual/adapter_model.safetensors](../week13/bilingual/adapter_model.safetensors)　1,858,056 字节
- [bilingual_runtime.json](../week13/bilingual_runtime.json)　180 字节
- [contrast/adapter_config.json](../week13/contrast/adapter_config.json)　976 字节
- [contrast/adapter_model.safetensors](../week13/contrast/adapter_model.safetensors)　1,858,056 字节
- [contrast_runtime.json](../week13/contrast_runtime.json)　178 字节
- [grounding.png](../week13/grounding.png)　172,896 字节
- [images.npz](../week13/images.npz)　`rgb` uint8 (200, 320, 320, 3)
- [language.png](../week13/language.png)　188,583 字节
- [probe.npz](../week13/probe.npz)　`mu` float32 (576,) · `sd` float32 (576,) · `w` float32 (4, 576) · `b` float32 (4,)
- [runtime.json](../week13/runtime.json)　401 字节

<a id="w14"></a>

## 第 14 周 · 连续位姿、松爪与编码器反馈

[第 14 周 · 连续位姿、松爪与编码器反馈](../week14/README.md)　·　`frame, slot, method` 定位一次回放。`checks` 按检查序号展开。`goal` 是目标真值，`pred` 是预测，`final` 是末次指令。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [actions.csv](../week14/actions.csv) | 3,072 | `frame` `scene` `robot` `split` `slot` `method` `instruction` `pred_x` `pred_y` `pred_yaw` `steps` `step0_x` `step0_y` `step0_yaw` `open0` `step1_x` `step1_y` `step1_yaw` `open1` `step2_x` `step2_y` `step2_yaw` `open2` |
| [checks.csv](../week14/checks.csv) | 1,024 | `robot` `frame` `scene` `slot` `split` `method` `check` `observed_x` `observed_y` `observed_yaw` `error_x` `error_y` `error_yaw` `open_prob` |
| [effects.csv](../week14/effects.csv) | 36 | `robot` `split` `baseline` `method` `frames` `gained` `lost` `delta_pp` `lo` `hi` |
| [encoder.csv](../week14/encoder.csv) | 512 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [hard_checks.csv](../week14/hard_checks.csv) | 1,024 | `robot` `frame` `scene` `slot` `split` `method` `check` `observed_x` `observed_y` `observed_yaw` `error_x` `error_y` `error_yaw` `open_prob` |
| [hard_encoder.csv](../week14/hard_encoder.csv) | 1,024 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [jaw.csv](../week14/jaw.csv) | 3 | `group` `n` `opens` `correct` |
| [labels.csv](../week14/labels.csv) | 1,920 | `frame` `robot` `scene` `split` `slot` `instruction` `goal_x` `goal_y` `goal_yaw` |
| [oracle.csv](../week14/oracle.csv) | 512 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [routing.csv](../week14/routing.csv) | 512 | `frame` `robot` `slot` `split` `hard_choice` `soft_top` `weight_A` `weight_B` `weight_C` `weight_D` |
| [runs.csv](../week14/runs.csv) | 3,072 | `robot` `frame` `scene` `slot` `split` `method` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` |
| [scores.csv](../week14/scores.csv) | 60 | `robot` `split` `method` `n` `ok` `success_pct` `within` `within_pct` `correct` `releases` `sim_s` `mean_xy_mm` `median_xy_mm` `p95_xy_mm` `correct_mean_xy_mm` `mean_yaw_deg` `median_yaw_deg` `p95_yaw_deg` `correct_mean_yaw_deg` |
| [training.csv](../week14/training.csv) | 15 | `step` `direct_xy` `direct_yaw` `spatial_xy` `spatial_yaw` `local_xy` `local_yaw` |

- [continuous.mp4](../week14/continuous.mp4)　1,313,147 字节
- [example.png](../week14/example.png)　523,536 字节
- [features.npz](../week14/features.npz)　`hidden` float32 (1920, 576) · `logits` float32 (1920, 4)
- [feedback.png](../week14/feedback.png)　180,512 字节
- [images.npz](../week14/images.npz)　`rgb` uint8 (480, 320, 320, 3)
- [policy.npz](../week14/policy.npz)　54 个数组，首键 `mu`
- [precision.png](../week14/precision.png)　216,096 字节
- [runtime.json](../week14/runtime.json)　259 字节

<a id="w15"></a>

## 第 15 周 · 动作块、ACT 与 Flow Matching

[第 15 周 · 动作块、ACT 与 Flow Matching](../week15/README.md)　·　`id` 对应数组行号。分支配对请用 `frame, slot`。比较机器人时用共同的 `scene` 和指令。`seeds` 是离线复测。

| CSV | 数据行 | 按文件顺序排列的字段 |
| --- | ---: | --- |
| [diversity.csv](../week15/diversity.csv) | 9 | `method` `seed` `requests` `draws` `left_pct` `right_pct` `center_pct` `both_pct` |
| [effects.csv](../week15/effects.csv) | 24 | `robot` `split` `baseline` `method` `gains` `losses` `delta_pp` `low_pp` `high_pp` `delta_jerk` `low_jerk` `high_jerk` |
| [extra_runtime.csv](../week15/extra_runtime.csv) | 6 | `method` `seed` `steps` `batch` `selected` `seconds` `peak_mib` `parameters` `gpu` `torch` `cuda` |
| [extra_training.csv](../week15/extra_training.csv) | 60 | `method` `seed` `step` `loss` `val_xy` `val_yaw` |
| [index.csv](../week15/index.csv) | 2,560 | `id` `method` `robot` `frame` `scene` `split` `slot` `instruction` `choice` `track_mm` `track_deg` |
| [joint.csv](../week15/joint.csv) | 96 | `method` `robot` `frame` `slot` `original_ms` `joint_ms` `max_delta` |
| [latency.csv](../week15/latency.csv) | 30 | `scope` `method` `robot` `n` `p50_ms` `p95_ms` |
| [modes.csv](../week15/modes.csv) | 4,608 | `method` `seed` `robot` `frame` `slot` `draws` `left` `right` `both` `center` `std_mm` `mean_abs_mode_error_mm` |
| [runs.csv](../week15/runs.csv) | 2,560 | `id` `method` `robot` `frame` `scene` `split` `slot` `instruction` `choice` `track_mm` `track_deg` `final_x` `final_y` `final_yaw` `xy_mm` `yaw_deg` `outcome` `released` `within` `sim_s` `clipped` `jerk` `cmd_jerk` |
| [runtime.csv](../week15/runtime.csv) | 3 | `method` `seed` `steps` `batch` `selected` `seconds` `peak_mib` `parameters` `gpu` `torch` `cuda` |
| [scores.csv](../week15/scores.csv) | 30 | `robot` `split` `method` `n` `correct` `ok` `success_pct` `within` `within_pct` `clipped` `mean_xy_mm` `median_xy_mm` `p95_xy_mm` `mean_yaw_deg` `median_yaw_deg` `p95_yaw_deg` `mean_jerk` `median_jerk` `p95_jerk` `mean_cmd_jerk` `median_cmd_jerk` `p95_cmd_jerk` `mean_track_mm` `median_track_mm` `p95_track_mm` `mean_track_deg` `median_track_deg` `p95_track_deg` `correct_xy_mm` `correct_yaw_deg` |
| [seeds.csv](../week15/seeds.csv) | 18 | `method` `seed` `robot` `n` `xy_mm` `yaw_deg` `p95_xy` `p95_yaw` |
| [timings.csv](../week15/timings.csv) | 1,820 | `scope` `method` `trial` `robot` `frame` `slot` `ms` |
| [training.csv](../week15/training.csv) | 30 | `method` `seed` `step` `loss` `val_xy` `val_yaw` |

- [act.npz](../week15/act.npz)　72 个数组，首键 `cls`
- [chunks.mp4](../week15/chunks.mp4)　1,589,774 字节
- [example.png](../week15/example.png)　120,473 字节
- [experts.npz](../week15/experts.npz)　`condition` float32 (2560, 7) · `residual` float32 (2560, 16, 3)
- [flow.npz](../week15/flow.npz)　`freq` float32 (4,) · `net.0.weight` float32 (192, 64) · `net.0.bias` float32 (192,) · `net.2.weight` float32 (192, 192) · `net.2.bias` float32 (192,) · `net.4.weight` float32 (192, 192) · `net.4.bias` float32 (192,) · `net.6.weight` float32 (48, 192) · `net.6.bias` float32 (48,)
- [mlp.npz](../week15/mlp.npz)　`net.0.weight` float32 (192, 7) · `net.0.bias` float32 (192,) · `net.2.weight` float32 (192, 192) · `net.2.bias` float32 (192,) · `net.4.weight` float32 (192, 192) · `net.4.bias` float32 (192,) · `net.6.weight` float32 (48, 192) · `net.6.bias` float32 (48,)
- [plans.npz](../week15/plans.npz)　`path` float64 (2560, 16, 3) · `noise` float32 (256, 16, 3)
- [routes.png](../week15/routes.png)　212,460 字节
- [tracks.npz](../week15/tracks.npz)　`xy_mm` float64 (2560, 17, 2)
- [tradeoff.png](../week15/tradeoff.png)　248,012 字节
