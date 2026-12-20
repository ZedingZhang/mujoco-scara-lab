"""Week 15: draw policy paths and measured inference/smoothness tradeoffs."""

import itertools

import numpy as np

import chunk_data as c
from plot_study import BLUE, GREEN, GRID, INK, MUTED, RED, Figure

ORANGE = "#AA561B"
NAMES = {
    "mlp": "MLP",
    "act": "ACT",
    "flow": "Flow · 8 步",
    "flow2": "Flow · 2 步",
    "filtered": "8 步＋滤波",
}
COLORS = [BLUE, ORANGE, GREEN, RED, "#087095"]


def routes():
    f = Figure(686)
    f.label(30, 42, "同一个目标，能生成几种走法？", 30, bold=True)
    f.label(
        30,
        91,
        "SO-101 的 256 条执行指令   /   彩线为 16 步预测轨迹，深色虚线为两条专家曲线。纵轴为 X 相对目标参考线的偏移。",
        17,
        MUTED,
    )
    _, _, _, goals = c.evaluation(("test", "shift"))
    plans = np.load(c.OUT / "plans.npz")["path"]
    modes = {r["method"]: r for r in c.read("diversity") if int(r["seed"]) == c.SEEDS[0]}
    for j, name in enumerate(c.METHODS):
        x = 24 + 388 * j
        color = COLORS[j]
        f.rect(x, 126, 374, 466)
        f.label(
            x + 20,
            159,
            ["MLP", "ACT   /   z = 0", "Flow Matching   /   8 步"][j],
            22,
            color,
            bold=True,
        )
        left = x + 49
        for yy in [-8, -4, 0, 4, 8]:
            y = 321 - yy * 15
            f.label(left - 10, y, str(yy), 14, MUTED, "rm")
            f.path([(left, y), (left + 304, y)], GRID)
        for k in [0, 4, 8, 12, 16]:
            f.label(left + 19 * k, 460, str(k), 14, MUTED, "mm")
        paths = plans[512 * j + 256 : 512 * j + 512, :, 0] - goals[256:, 0, None] * c.PROFILE

        def curve(a, left=left):
            return [(left + i * 19, 321 - 15 * v) for i, v in enumerate(np.r_[0, a])]

        for a in paths:
            f.path(curve(a), ["#B9C8FC", "#E6B989", "#95D4C7"][j], 1)
        for q in [0.1, 0.5, 0.9]:
            f.path(curve(np.quantile(paths, q, axis=0)), color, 2)
        for sign in [-1, 1]:
            pts = curve(c.BEND * sign)
            for a, b in itertools.pairwise(pts):
                f.path([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)], INK, 2)
        f.label(x + 18, 503, "离线采样覆盖两种走法的指令占比", 17, MUTED)
        f.label(x + 18, 552, f"{float(modes[name]['both_pct']):.1f}%", 32, color, bold=True)
    f.label(
        30,
        622,
        "深色实线表示逐步 P10、P50、P90。上图为实际下发前的预测，每条指令仅取一次。横轴为动作步，纵轴单位为 mm。",
        16,
        MUTED,
    )
    f.label(
        30,
        657,
        "下方比例另测双平台 512 条请求，每条采样 32 次。ACT 改用先验采样，至少各一次在中点靠近 ±4 mm（容差 1 mm）即计入。",
        16,
        MUTED,
    )
    f.image.save(c.OUT / "routes.png", optimize=True)


def tradeoff():
    f = Figure(868)
    f.label(30, 42, "生成速度和工件运动平滑度", 30, bold=True)
    f.label(
        30,
        89,
        "同一 RTX 3060   /   批量 1   /   每个动作块 1.6 秒。各图从零起算，数值越低越好。",
        18,
        MUTED,
    )
    scores = {(r["robot"], r["method"]): r for r in c.read("scores") if r["split"] == "all"}
    times = {(r["scope"], r["method"]): r for r in c.read("latency") if r["robot"] == "all"}
    for j, (title, unit, key) in enumerate(
        [
            ("动作头推理", "中位数 · ms", "head"),
            ("图文至动作块 · 原流程", "中位数 · ms", "full"),
            ("SCARA 工件加加速度", "平均 RMS · mm/s³", "scara"),
            ("SO-101 工件加加速度", "平均 RMS · mm/s³", "so101"),
        ]
    ):
        x, y = 25 + j % 2 * 584, 126 + j // 2 * 265
        f.rect(x, y, 566, 248)
        f.label(x + 18, y + 32, title, 21, bold=True)
        f.label(x + 545, y + 32, unit, 16, MUTED, "rm")
        values = [
            float(times[key, k]["p50_ms"] if j < 2 else scores[key, k]["mean_jerk"]) for k in NAMES
        ]
        for i, (label, v) in enumerate(zip(NAMES.values(), values, strict=True)):
            b = y + 76 + i * 36
            f.label(x + 18, b, label, 17, INK)
            f.rect(x + 137, b - 7, 315, 14, "#EDF2F7", 3)
            f.rect(x + 137, b - 7, 315 * v / max(values), 14, COLORS[i], 3)
            f.label(
                x + 545,
                b,
                f"{v:.3f}" if j == 0 else f"{v:.2f}" if j == 1 else f"{v:,.0f}",
                17,
                COLORS[i],
                "rm",
                True,
            )
    f.label(
        30,
        681,
        "上排为 GPU 同步的墙钟时间。下排取搬运阶段工件实际 XY 轨迹，100 ms 采样，每台机械臂每种策略 256 次。",
        17,
        MUTED,
    )
    f.rect(25, 716, 1150, 126, "#15354B")
    f.label(
        45,
        747,
        "联合预处理  /  独立配对计时，每种模型 32 组。相同图像、指令和噪声，比较图文至动作块的延迟中位数。",
        17,
        "#D5E6F1",
    )
    pairs = c.read("joint")
    for j, name in enumerate(c.METHODS):
        a, b = [
            np.median([float(r[key]) for r in pairs if r["method"] == name])
            for key in ("original_ms", "joint_ms")
        ]
        f.label(45 + j * 373, 799, f"{NAMES[name]}    {a:.1f} → {b:.1f} ms", 21, "#8EEDD1", bold=True)
    f.image.save(c.OUT / "tradeoff.png", optimize=True)


if __name__ == "__main__":
    routes()
    tradeoff()
