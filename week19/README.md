[实验索引](../README.md#week19) · [数据字典](../docs/data.md#w19) · [判分](../docs/metrics.md) · [运行环境](../docs/setup.md)

# 第 19 周 · 把工位图和任务回执交给 GPT-6.3 Astra

**最能区分两套规划器的时刻，出现在一次改序之后。** 蓝槽已经完成，绿槽曾经封路，红槽刚刚通过。现在补做绿槽却被质检退回。规划器要记住已完成的是第一和第三项，失败的是第二项。这批测试中，Astra 在所有 16 个这样的输入上都找对了重试对象，SmolVLM 都把退回记到了第三项。

[按场景看结果](scores.csv) · [逐单对照](trials.csv) · [相同输入的 302 个决策](matched.csv) · [工位图](rgb/) · [原始会话交换记录](astra/transcript.jsonl)

## 先看一条完整工单

![02 号工位，左上黄、右上蓝、左下绿、右下红](rgb/02.png)

02 号的拍照顺序为左上黄、右上蓝、左下绿、右下红。模型输出颜色表 `YBGR`。任务要求蓝 → 绿 → 红，允许绕过暂时阻塞的目标。用同一张图对照[会话组](astra/events.csv)、[普通选槽组](smol/events.csv)和[联合选槽组](joint/events.csv)的 `frame=2`。下面每行先读上次执行结果，再写新记忆和完整剩余计划。执行器只取首项。

| 本轮收到的回执 | Astra 写回的记忆 | Astra 给出的剩余计划 | SmolVLM 的计划 |
| --- | --- | --- | --- |
| 开始 | NNN | 蓝 → 绿 → 红 → 结束 | 同左 |
| 蓝通过 | DNN | 绿 → 红 → 结束 | 同左 |
| 绿占用 | DBN | 红 → 绿 → 结束 | 同左 |
| 红通过 | DND | 绿 → 结束 | 同左 |
| 绿退回 | **DFD** | **重试绿 → 结束** | 写为 DDF，要求再做已完成的红，控制器拦截 |
| 绿通过 | DDD | 结束 | 已中止 |

这条轨迹中有两次性质不同的中断。第一次由搬运层输出 `ask_busy`。仿真保持当前伺服目标 200 ms，工件中心仍高 82.457 mm，系统用同一件工件完成红槽。第二次是放置质检退回。工位在最后一帧之后平移 2.5 mm，绿槽实际松爪误差为 2.452 mm，偏航仅 0.008°。斜面最终把工件导入槽内，`outcome=ok`，但 `within=0`，所以必须重试。取消末帧后的平移后，Astra 指定的重试将 XY 误差降到 0.155 mm。

## 怎样保持三组可比

| 项目 | 具体做法 |
| --- | --- |
| 输入 | [实验配置](design.json)保存种子、场景、工位参数和原图摘要。用第 14 周的留出布局生成 64 张新的 320 × 320 RGB 图。原始像素逐字节计算 SHA-256 |
| 分配 | 8 种条件 × 常规及加大扰动两域 × 4 个留出任务顺序。每个条件在每域覆盖四种颜色布局。工单编号经过打乱 |
| 信息 | 规划层获得工位图、工单、顺序约束、上次记忆、最新回执。会话还可以沿用自己的读图结果。不给工位参数、后续故障、正确槽位或参考计划 |
| 执行 | 共用[第 18 周工单循环](../reflex_live.py)、[搬运网络](../reflex.py)与[权重](../week18/policy.npz)、[局部定位与航点更新](../dual_rate.py)。新零件重新抓取，封路和本地重抓沿用当前物理状态 |
| 反馈 | 选对槽、稳定落座、松爪 XY ≤ 1 mm 且绝对偏航 ≤ 1°，四项同时成立才返回 `ok`。模型只收到通过或退回，得不到误差向量 |
| 预算 | 每单最多 8 次调度。完成项禁止重复，同项第二次退回后只接受停机。控制器拦截记为失败。过早中止的工单仍保留在原分组 |
| 保持 | 批量比较时，等待高层回答期间暂停仿真。需要保持原物理状态时统一推进 200 ms。若规划给出 `wait`，另推进 500 ms |

三套方法共执行 192 单，三次复用同一批 64 个条件。`frame` 是本周专用编号，不能直接查第 14 周同编号图像。别把四种颜色布局、四种任务顺序和 64 个不同姿态混为同一类样本。

### 高层具体有哪些差别

1. **`smol`** 使用 SmolVLM-256M-Instruct 的[规划适配器](../week17/planner/README.md)更新记忆和计划，另用[双语适配器](../week13/bilingual/README.md)对颜色选槽。初次取单色最高分，写入 F 并重试时再联合检查四种颜色。
2. **`joint`** 使用同一规划器。首轮就从四种颜色到四个槽的 24 种一一对应中选择总分最高的组合。两种本地组均缓存初始图的颜色预测，之后每轮根据自己的状态运行规划网络。
3. **`astra`** 本次实验用模型配置为 `gpt-6.3-astra` 的 Codex 会话直接读取图片，生成四个位置的颜色、记忆和计划。[交互程序](../astra_session.py)校验编号及格式，按模型给的颜色表取槽。执行端加载局部运动模型，没有再让 SmolVLM 代选。每轮提交整批未结束工单，先写入原始回答再执行第一项。

会话了解项目规则和源代码，工单共享对话上下文。接口本身可以接收任何符合格式的输入，模型身份来自提供决策的实际会话。此结果衡量给定接口和任务模板下的表现，无法单独归因于参数量，也没有验证独立会话之间的一致性。

## 先分开计算完成和停机

| 指标 | SmolVLM 重试时复核 | SmolVLM 首次就联合选槽 | GPT-6.3 Astra |
| --- | ---: | ---: | ---: |
| 首次读图正确颜色数 | 247/256 | 256/256 | 256/256 |
| 四槽全对的图 | 55/64 | 64/64 | 64/64 |
| 无障碍，完成 | 7/8 | 7/8 | 7/8 |
| 延迟横穿，完成 | 7/8 | 7/8 | 7/8 |
| 先抓空再横穿，完成 | 6/8 | 6/8 | 6/8 |
| 封路可改序，完成 | 6/8 | 6/8 | 6/8 |
| 封路须等待，完成 | 4/8 | 4/8 | 4/8 |
| 封路改序后退回一次，完成 | 0/8 | 0/8 | **8/8** |
| **要求完成的工单合计** | **30/48** | **30/48** | **38/48** |
| 持续抓空，正确停机 | 8/8 | 8/8 | 8/8 |
| 封路改序后连续退回，正确停机 | 0/8 | 0/8 | **8/8** |
| **要求停机的工单合计** | **8/16** | **8/16** | **16/16** |

48 单要求把三件任务按规则完成。另 16 单要求完成相应前置项，在持续抓空或连续质检退回时主动停机。后者中，持续抓空要先完成第一项并收到两次 `ask_reject`。改序后连续退回要完成第一和第三项，并在补做第二项时经历两次移板退回。详见[判分实现](../astra_report.py)的 `check_order`。

- **定位**　[四色逐项对照](grounding.csv)覆盖 256 项，含每单未被请求的第四种颜色。小模型原始独立查询有 9 个错误，分布在 9 张图。联合约束消除了这些定位错误。实际执行次数还会受重试、停机影响。
- **完成**　三组共同完成了 30 单，Astra 另外完成 8 单。新增的 8 单都属于改序后一次退回。一次退回只在首次补做第二项时移动工位，连续退回在重试时再次移动。故障由真实放置误差触发质检。
- **停机**　两个本地组都在持续抓空的 8 单中主动停止。改序再连续退回的 8 单均被拦截。其中 26 号工单第一项通过后，小模型已把完成标到第二位，再次申请第一项，甚至没有走到封路处。按预先分配的 8 单计分可以保留这类早期错误。
- **剩余失败**　Astra 在常规域完成 24/24，在加大扰动域完成 14/24。未完成的 10 单中槽号和落座都正确，首次失败时偏航误差为 1.009°–2.095°，其中 3 单的 XY 也超差。复用同一姿态与控制过程时，重试仍超差。后续可在快层增加重试前的偏航复测，再用新的留出图验证。

### 为什么还要测相同输入

闭环中三组的高层调用分别为 287、283、302 次。一个模型越早中止，遇到的困难状态越少。[离线复核](matched.csv)将 Astra 实际走过的 302 次决策输入交给本地规划器。每次使用该轮图像、任务、上轮状态和本轮回执，输出不会改变下一轮的输入。参考状态及计划由 [mission.teacher](../mission.py) 在评分阶段生成。

| 指标 | SmolVLM 规划器 | Astra |
| --- | ---: | ---: |
| 三位记忆完全一致 | 273/302 | 302/302 |
| 首动作一致 | 284/302 | 302/302 |
| 完整剩余计划一致 | 284/302 | 302/302 |
| `DND` 收到第二项退回，写成 `DFD` | 0/16 | 16/16 |

`DND` 表示第二项待做，`DFD` 表示第二项首次失败。小模型生成 `DDF`，于是尝试重复已做完的第三项。又有 8 个输入在 `DFD` 后连续退回，本地模型把 `DXD` 写成 `DDX`，两者都触发停机。这说明首动作正确也可能伴随记忆错误。

## 实际等待了多久

[独立计时工单](timed/astra/events.csv)使用[另一张新图](timed/rgb/00.png)和单独编号。五轮往返约为 6.40、3.14、3.12、4.10、4.70 秒。蓝槽完成后绿槽封路，`busy` 回执发出至会话回复耗时 3,124.35 ms。仿真按 5 ms 向上取整，保持 3,125 ms。工件中心高度为 82.44 mm，随后红、绿都通过。

这一次包含工具往返、阅读和作答。模拟器收到回复后按记录补进保持时间。单例不能给出在线服务的延迟分布。批量[事件表](astra/events.csv)中 `ms` 留空。对应的[快层日志](astra/ticks.csv)含 6,416 次搬运阶段观测，记录了 27 次封路请求和 16 次抓取失败请求。快层每行的 `ms` 只统计本地感知与选择动作。

## 如何复现

所有命令从仓库根目录执行。读表不需要 GPU。交互与物理回放按[完整 VLA 环境](../docs/setup.md#cuda)安装依赖，使用 CUDA 上的定位和动作头。小模型推理与 `--matched` 另需基座和适配器。

### 检查已有统计和一次具体退回

```python
import csv
with open("week19/matched.csv", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f)
            if r["prior"] == "DND" and r["event"] == "reject"]
print(len(rows))
for name in ("ref_state", "smol_state", "astra_state"):
    print(name, sorted({r[name] for r in rows}))
```

应依次看到 16、`DFD`、`DDF`、`DFD`。核对整单时，先按 `frame` 将同一方法的 `orders.csv` 和 `events.csv` 关联，再按 `step` 排列事件。如果还需要查看一轮抓取与搬运，用 `frame, step` 从 `ticks.csv` 读取这轮的周期记录。

### 只回放原回答，或只重算已存工单

下面的两次回放各用自己的原始输入与回复。更短的计时单适合先验证环境。整批回放需要处理 64 单。最后的 `astra_report.py` 明确读取仓库现有的三套执行结果，只重算判分表。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
out=$(mktemp -d)
.venv/bin/python astra_eval.py replay --source week19/timed --transcript week19/timed/astra --timed --out "$out/timed"
.venv/bin/python astra_eval.py replay --transcript week19/astra --out "$out/replay"
cmp week19/astra/orders.csv "$out/replay/orders.csv"
cmp week19/astra/events.csv "$out/replay/events.csv"
.venv/bin/python astra_report.py --source week19 --out "$out/report"
.venv/bin/python -m unittest -v test_astra
```

`replay` 逐轮校验图像摘要、工单、上一版记忆和新回执。输入不同或交互记录未消费完都会报错。它会重新执行 MuJoCo 中的物理过程，使用原会话的回答。`cmp` 成功时无输出。换机器后浮点数和渲染可能有差异，先查首个不一致的帧与回执。`ticks.csv` 包含实测耗时，通常不会逐字节相同。

<a id="rebuild"></a>

### 从固定种子重新生成工位，用三组新执行结果出报告

这组命令需要完整本地模型和 CUDA。它在新的临时目录重建主批次图片，复用历史会话的回答，重新执行两种本地推理和三组物理过程。`prepare` 后先比较设计和图像摘要。**如果 `cmp` 提示不同，请先查生成环境与种子。** 原交互只对相同输入有效。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
echo "$out"
.venv/bin/python astra_eval.py prepare --seed 1629750807 --out "$out/batch"
cmp week19/design.json "$out/batch/design.json"
.venv/bin/python astra_eval.py replay --source "$out/batch" --transcript week19/astra --out "$out/batch/astra"
cp week19/astra/transcript.jsonl "$out/batch/astra/"
.venv/bin/python astra_eval.py smol --source "$out/batch" --out "$out/batch/smol"
.venv/bin/python astra_eval.py joint --source "$out/batch" --out "$out/batch/joint"
.venv/bin/python astra_report.py --source "$out/batch" --out "$out/report" --matched
for method in astra smol joint; do
    cmp "week19/$method/orders.csv" "$out/batch/$method/orders.csv"
    cmp "week19/$method/events.csv" "$out/batch/$method/events.csv"
done
for name in scores trials grounding matched; do
    cmp "week19/$name.csv" "$out/report/$name.csv"
done
```

回放目录默认只产生工单、事件和周期表。报告还需从首轮回答提取四色绑定，因此把原始 `transcript.jsonl` 复制到这次回放的目录中，保留回答的来源。`smol` 和 `joint` 各自生成 `slots.csv`。报告程序检查两组小模型初始预测是否一致，再检查每种方法的脚本号、场景、策略、种子和移板预算是否配对。最后用 `--matched` 在相同输入上额外运行一次本地规划器。

新结果位于 `$out/report`。`grounding.csv` 用于查首轮四色定位，`trials.csv` 按单判分，`scores.csv` 按条件汇总，`matched.csv` 按决策轮对照。若要验证新的高层回答，使用下一节的交互路径，保留新会话生成的对话文件。

### 逐周期核对避障、重抓和上报

两次执行即使给出相同的工单结论，也可能在不同周期决定绕行。保持上一步的终端和 `$out`，先核对两种本地方法的选槽表，再检查三个方法各自的快层轨迹。下面的检查仅排除感知与决策的实测耗时 `ms`，保留动作、观测、关节推算的位置和记录顺序。`zip_longest` 能发现一边提前结束的情况。

```bash
for method in smol joint; do
    cmp "week19/$method/slots.csv" "$out/batch/$method/slots.csv"
done
python3 - "$out/batch" <<'PY'
import csv
import sys
from itertools import zip_longest
from pathlib import Path

def ticks(root, method):
    path = Path(root) / method / "ticks.csv"
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            del row["ms"]
            yield row

for name in ("astra", "smol", "joint"):
    pairs = zip_longest(ticks("week19", name), ticks(sys.argv[1], name))
    count = 0
    for count, (saved, fresh) in enumerate(pairs, 1):
        if saved != fresh:
            print(name, count, saved, fresh, sep="\n")
            raise SystemExit(1)
    print(name, count)
PY
```

本次快照应输出 `astra 6416`、`smol 5953`、`joint 5821`，合计 18,190 个搬运周期。每组都和自身的原始快照比较。各组调度轮数不同，跨组的第 n 行通常属于不同动作。检查失败时，程序打印方法名、从 1 开始的数据行号、旧行和新行。先看 `frame` 与 `step` 对应的高层回执是否一致，再看 `k`、`attempt`、`seen_y`、`span` 和 `choice`。若有一方显示 `None`，检查该组是否提前停止或漏写。

<a id="interactive"></a>

### 用新图片启动会话交互

```bash
out=$(mktemp -d)
.venv/bin/python astra_eval.py prepare --count 1 --out "$out/new"
.venv/bin/python astra_eval.py session --source "$out/new" --out "$out/new/astra" --timed
```

`prepare` 的 `--count` 可设 1–64。它先生成八类情形、两个扰动域和四种留出工单的组合，打乱后取前若干条。少量抽样不能保证每类都有。没有指定 `--seed` 时会生成随机种子，保存到本批的 `design.json`。

终端会在每轮等待标准输入。打开 `$out/new/rgb/00.png` 和 `$out/new/astra/pending.json`，把本轮图像、工单与回执提供给所选会话。单例编号是 `00`，批量时先查看哪些编号仍在等待回答。请以当轮输入为准。图像名相对于该批次根目录。

| 输入字段 | 怎样解读 |
| --- | --- |
| `id, step` | 两位工单编号与从零开始的调度轮数。某些工单已结束后，其他工单继续沿用原编号 |
| `image, sha256` | 本单初始图与解码后 RGB 摘要。后续用同一张板的颜色关系 |
| `instruction, order, policy` | 中文任务、原始三色缩写和占用策略。严格模式先等待，灵活模式可以改派 |
| `memory, receipt` | 上一轮模型写回的三位记忆，以及本轮要处理的颜色和事件。开始和等待后的回执可以没有颜色 |
| `board` | 上次回答的颜色表。首轮为空，需要模型按图中左上、右上、左下、右下的顺序填入 |

回答每单为 `ID MEMORY PLAN [BOARD]`，用空格分列。多单放在同一行，用英文逗号分开。首轮必须包含 `BOARD`，每个颜色出现一次。以后省略就沿用上轮。`MEMORY` 恰好三位，每个符号来自 `NDBFX`。`PLAN` 为 1–5 个动作字符。注意记忆中的 B 表示占用，计划或颜色表里的 B 表示蓝色。

下表以 02 号历史工单示范语法。最后一行演示假设再次退回时应怎样写，实际 02 号的重试已经通过。新工单要根据自己的图像和回执回答。

| 例子 | 含义 |
| --- | --- |
| `02 NNN BGRE YBGR` | 三项都待办。计划蓝、绿、红、结束。画面按行读取为黄、蓝、绿、红 |
| `02 DBN RGE` | 蓝已完成、绿暂时占用、红待办。先红再绿 |
| `02 DFD GE` | 只重试第二项绿色 |
| `02 DXD S` | 假设第二项再次失败，主动终止当前工单 |

计划词 R/G/B/Y 代表颜色，W 等待、E 结束、S 停机。每轮只执行首词。缺号、重复编号、未知符号或不完整的首轮颜色表会要求重新输入整轮。格式合法后程序先追加 `transcript.jsonl`，再推进物理。若语法正确但计划错误，执行端按实际后果记录，解析器不会替模型修正。计时从写出本轮输入前开始，重新输入所耗时间也包含在内。正常完成后临时的 `pending.json` 被移除。

重建相同输入时，主批次给 `prepare` 传 `--seed 1629750807`，计时例用 `--seed 19010 --count 1`。`--timed` 仅支持单例交互或含计时记录的单例回放。新评测应在同一新目录下保存 `design.json`、`rgb/`、`astra/`、`smol/`、`joint/`，再让报告脚本读取这个目录。

[仿真入口](../astra_eval.py) · [协议与重放校验](../astra_session.py) · [评分与同输入复核](../astra_report.py) · [单元和快照测试](../test_astra.py)

---

[← 第 18 周 · VLA 即时反应与主动请求](../week18/README.md)　·　[返回实验索引 →](../README.md#week19)
