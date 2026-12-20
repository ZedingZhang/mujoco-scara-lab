# 从 MuJoCo 场景到视觉语言动作的代码导览

[项目首页](../README.md) · [环境和命令](setup.md) · [坐标与指标](metrics.md) · [数据字典](data.md)

仓库采用扁平的 Python 模块布局。根目录保存仿真与训练程序，`weekN/` 保存该阶段的实验报告、已发布数据、权重和媒体。按任务选入口即可。比如只改第十五周的动作损失，可以直接用已有专家数据，跳过前十四周的训练。

## 读代码之前先选一条路径

| 想回答的问题 | 建议的阅读顺序 | 用来核查的证据 |
| --- | --- | --- |
| 工件为什么没放平 | [基础回合](../arm.py) → [接触时序](../study.py) → [几何校验](../asset_check.py) | [五组反例](../week1/README.md) |
| 相机什么时候值得信任 | [相对定位](../vision.py) → [CNN](../imitate.py) → [融合](../hybrid.py) | [观测帧](../week5/frames.csv)与[回合](../week5/runs.csv) |
| 视觉之后还能做什么 | [接触动作](../contact.py) → [PPO 训练](../train_residual.py) → [同状态评测](../residual_eval.py) | [探测与横移消融](../week6/README.md) |
| 如何在两个进程间调用策略 | [启动器](../ros7.sh) → [协议](../ros_link.py) → [服务端](../ros_policy.py) → [客户端](../deployment.py) | [注入与实测时间](../week7/README.md) |
| 换臂后动作如何执行 | [SO-101](../so101.py) → [迁移评测](../transfer.py) → [关节记录](../dryrun.py) → [平面位姿](../planar.py) | [第八周](../week8/README.md)与[第九周](../week9/README.md) |
| 如何减少目标域示范 | [姿态示范](../pose_demos.py) → [适配数据](../adapt_data.py) → [主动感知](../active.py) | [微调与遗忘](../week11/README.md)和[复查消融](../week12/README.md) |
| 如何从一条指令生成轨迹 | [选槽](../vla_eval.py) → [局部定位](../continuous_demo.py) → [在线动作块](../chunk_live.py) | [从编号还原实测轨迹](data.md#w15) |

## 1. 运行时与训练时如何分开

```mermaid
flowchart TD
    A[MuJoCo 场景与机器人] --> B[图像或关节观测]
    B --> C[单槽几何与学习策略]
    B --> D[四槽图文选槽与局部位姿]
    C --> E[目标修正或接触动作]
    D --> F[连续指令或动作块]
    E --> G[各平台逆解与控制周期]
    F --> G
    G --> H[积分与接触]
    H --> I[记录实际工件位姿]
    I --> J[松爪精度和撤离后落座]
    A -. 场景目标 .-> J
    A -. 专家与训练标签 .-> K[离线训练]
    K -. 权重 .-> C
    K -. 权重 .-> D
    K -. 权重 .-> F
```

图中两条主线对应不同的工位。第一条用单槽做视觉和接触闭环。第二条用四槽测试语言目标、连续位姿和多步动作。各周选择其中的部分模块，ROS 2 服务覆盖第七、八周的接口。后续 VLA 评测直接运行 Python 脚本。

- **场景层**掌握真实的夹具位置、工件状态与扰动脚本。专家可以用这些量生成训练标签，评分程序用它们检查误差。有真值输入的对照组需单独标明。
- **策略层**读取该组允许使用的观测。检查视觉输入时应查看送进策略的图像、裁剪方式或缓存特征，展示视频还会绘制标记和字幕。
- **执行层**把任务空间目标变换到关节空间。逆解、限幅、关节跟踪、夹爪接触都可能引入新误差。评分读取实际工件。仅比较网络输出与标签会漏掉这些因素。

## 2. 基础机械臂怎样完成一次抓放

1. [arm.cell_xml](../arm.py) 在 [scara.xml](../scara.xml) 中插入指定外扩量与转折高度的导轨。`build` 编译场景，`fixture` 还处理摩擦和步长。要复核碰撞面，使用[网格导出](../export_fixture.py)及[校验程序](../asset_check.py)。直接打开 XML 模板会漏掉动态生成的几何。
2. `trial` 设置工件、夹具和策略。`camera_x` 用俯视图计算绿色区域对应的 X，固定坐标模式直接用名义放置点。`trajectory` 生成取放参考，`ik` 求平面、升降、腕转和夹指的关节目标。
3. SCARA 每 5 ms 更新一次控制。1 ms 积分步长下每次控制间隔包含 5 次物理更新，0.25 ms 时包含 20 次。相同动作时刻下的接触积分仍可能不同。步长实验必须保留相同的控制周期、轨迹与判分窗口。
4. 工件在指间自由运动。程序依次检查抬升、持件、松爪前的横向误差与撤离后的稳定性。`settled` 检查几何包络、高度、倾角和速度。多轴场景转到 [planar.seated](../planar.py) 在槽的局部坐标系判断。
5. [replay.py](../replay.py) 和 [comparison.py](../comparison.py) 负责回放与对照视频。检查接触时序时使用物理时间和原始状态，慢放帧数无法换算为控制延迟。

第 3 周的视觉控制在悬停、下降或松爪前安排额外观测。第 6 周可以在接触后抬起再横移。第 7 周还要区分图像采集、消息到达和动作生效三个时刻。若相机拍到上一条命令执行前的状态，即使这次网络推理很快，也可能重复补偿。

## 3. 哪些学习产物会被后续代码读取

| 阶段 | 从数据到评测 | 跨阶段需要保留的内容 |
| --- | --- | --- |
| 单轴模仿 | [demos](../demos.py) → [imitate](../imitate.py) → [benchmark](../benchmark.py) | [增强 CNN](../week4/aug.npz) 与图像处理逻辑进入混合策略 |
| 混合与接触 | [hybrid](../hybrid.py) → [contact](../contact.py) → [residual_eval](../residual_eval.py) | [置信度表](../week5/confidence.json)随估计器和阈值一起解释。策略服务还需要 [PPO 权重](../week6/actor.npz) |
| 三自由度视觉 | [pose_demos](../pose_demos.py) → [pose_train](../pose_train.py) → [pose_eval](../pose_eval.py) | [增强 RGB](../week10/aug.npz) 与单轴模型同名，输入和输出维度不同。[silhouette](../silhouette.py) 实现几何处理 |
| 跨平台适配 | [adapt_data](../adapt_data.py) → [adapt_train](../adapt_train.py) → [adapt_eval](../adapt_eval.py) | 第十二周固定读取 [joint_200_1101](../week11/weights/joint_200_1101.npz)。按种子、预算和训练方式选文件 |
| 主动感知 | [active_collect](../active_collect.py) → [active_train](../active_train.py) → [active_eval](../active_eval.py) → [active_report](../active_report.py) | 数据聚合访问策略实际到达的状态。换基础策略后应重新采集，再比较是否需要增加复查 |
| 视觉语言 | [vla_cell](../vla_cell.py) → [vla_language](../vla_language.py) → [vla_train](../vla_train.py) → [vla_eval](../vla_eval.py) | [vla_model](../vla_model.py) 固定基座和词元顺序。连续动作沿用[双语适配器](../week13/bilingual/README.md)。[vla_physics](../vla_physics.py) 负责离散动作物理评测 |

同一条轨迹可能包含多帧，同一幅图可以有四条指令。拆分训练、验证与测试时，应先确定脚本、轨迹或布局属于哪个集合，再展开为样本。复查模型的独立性时同时检查权重来源与调参数据。按 CSV 行随机切分会让同一布局或轨迹进入多个集合。

## 4. 连续动作的两条执行路径

### 第十四周的低位反馈

[continuous_data.py](../continuous_data.py) 保存画面及目标。[continuous_features.py](../continuous_features.py) 从冻结的双语模型提取图文特征和四个候选分数。[continuous_model.py](../continuous_model.py) 与 [continuous_train.py](../continuous_train.py) 定义、训练局部动作模型。[continuous_actions.py](../continuous_actions.py) 把预测变成动作序列。

[continuous_sim.py](../continuous_sim.py) 执行可预计算的分支。[continuous_encoder.py](../continuous_encoder.py) 在执行途中读取关节状态，修正受扰指令。对比时用同一请求匹配各分支，再由 [continuous_report.py](../continuous_report.py) 汇总。要查选槽，请从 [routing.csv](../week14/routing.csv) 开始。要查真实工件误差，请读执行记录。

### 第十五周的整段预测

| 顺序 | 代码 | 输入、输出与关键约束 |
| --- | --- | --- |
| 1 | [chunk_data](../chunk_data.py) | 训练从 SCARA 目标合成双路线专家。评测按 `frame, instruction` 连接第十四周的标签和 `hard` 预测。四维独热来自缓存 logits 的最大值 |
| 2 | [chunk_model](../chunk_model.py)、[chunk_train](../chunk_train.py) | 输入 7 维条件，输出 16 × 3 残差。三种模型单独训练，记录验证选择与运行时间 |
| 3 | [chunk_predict](../chunk_predict.py) | 反归一化并叠加名义运动，保存[请求索引](../week15/index.csv)和[预测](../week15/plans.npz)。流模型的积分步数与航点数独立 |
| 4 | [chunk_sim](../chunk_sim.py) | `execute` 把 100 ms 间隔的航点插值给 SCARA 或 SO-101。保存[回合](../week15/runs.csv)与[轨迹](../week15/tracks.npz)。第一个实测点是悬停起点 |
| 5 | [chunk_audit](../chunk_audit.py)、[chunk_report](../chunk_report.py) | 额外训练种子和多次采样用于离线审计。主物理结果取单次动作。按图像分组统计配对差异 |
| 6 | [chunk_live](../chunk_live.py) | 直接从图像和指令重新推理。延迟需要在这里测量，缓存分数的批量回放无法测出前端耗时 |
| 7 | [plot_chunk](../plot_chunk.py)、[chunk_video](../chunk_video.py) | 前者绘制路线、平滑度和延迟，后者回放固定请求。先确认计时表和轨迹均来自期望版本 |

`slot` 是评分需要的目标编号。预测位姿和选槽应由图文输入决定。修改数据连接时可故意检查一条错槽记录，如果预测在连接后变成了正确槽，先检查是否误用了真值列。复现同一条 Flow 轨迹时，还要保持初始噪声、模型权重与积分步数一致。

## 5. 改动之后从哪里重新运行

| 发生变化的部分 | 可以继续使用 | 应重新生成或复核 |
| --- | --- | --- |
| 图注、颜色、布局 | 对应原始表与统计表 | 绘图脚本及引用图片的页面 |
| 成功阈值或误差统计 | 能覆盖新口径的逐条原始量 | 汇总、配对统计及图表。若只存了最终布尔值，要重放取得窗口状态 |
| 导轨、摩擦、步长、关节限位 | 不受变动影响的外部指令 | 场景校验、受影响的快照、物理结果与视频。若画面或专家标签改变，还要更新训练输入 |
| CNN、融合校准、PPO | 未改动的源画面与任务脚本 | 受影响的置信度分组、分支初始状态及下游评测 |
| 适配器、词表或图像处理 | 布局和已有原始图文 | 第十四周特征与相应预测、后续动作与物理回放。按实际使用的特征决定是否重训动作模型 |
| 动作块网络、损失 | 未改变定义的专家块、冻结前端与划分 | 训练、预测、回放、额外种子、计时与图表 |
| 仅修改 Flow 积分步数 | 原速度场权重 | 相同初始噪声下的航点、物理回放、延迟、统计与视频 |

## 6. 最小排查顺序

1. 先用[运行手册](setup.md#base)的固定坐标与 RGB 单例确认物理、图像和单位。
2. 找到同一脚本或同一请求，先比较目标、原始观测和策略预测，再比较限幅后的指令、实际工件与撤离结果。保持配对，避免用另一条随机轨迹解释当前失败。
3. 分别查[符号与阈值](metrics.md)和[字段字典](data.md)。未松爪、错槽、已松爪但超差、已对准却未落平需要不同的修复。
4. 运行对应周末尾列出的测试。跨平台或共享函数有改动时，再按[完整环境](setup.md#ros)运行 `./ros7.sh test`。核对跳过项、输出目录与 `git status --short`。
5. 训练会写入同名权重。三张 LoRA 模型卡用 HTML 注释 `scara-card` 与 `/scara-card` 标明手写区域。改卡时保留这对标记。若训练数据或结果改变，还需人工更新卡中对应的评测数字。
