"""Render the independent week-12 results from CSV data."""

from PIL import ImageColor

import active as ac
import active_eval as ev
from plot_study import BLUE, GREEN, GRID, INK, MUTED, Figure

NAMES = {
    "joint": "原联合 CNN",
    "prior": "几何先验",
    "round1": "第一轮",
    "dagger": "两轮 DAgger",
    "burst": "三帧单次",
    "fixed": "固定三次",
    "motion": "按动作复查",
    "active": "不确定性复查",
    "guard": "限幅后复查",
}
ROBOTS = {"so101": "SO-101", "scara": "SCARA"}


def accuracy(data):
    f = Figure(935)
    f.label(28, 36, "松爪前的位置和角度能同时达标吗？", 30, bold=True)
    f.label(
        28,
        79,
        "独立验证   /   绿色条为双达标率，蓝点为装配成功率。每行分别统计两台机械臂。",
        18,
        MUTED,
    )
    for j, (domain, title) in enumerate(
        (
            ("main", "四种工况   ·   每策略 96 次"),
            ("hard", "换色组合压力及短暂遮挡   ·   每策略 48 次"),
        )
    ):
        top = 113 + j * 385
        f.rect(25, top, 1150, 368)
        f.label(45, top + 32, title, 20, bold=True)
        for ri, name in enumerate(ROBOTS.values()):
            left = 224 + 472 * ri
            f.label(left + 290, top + 32, name, 21, INK, "mm", True)
            for k in range(3):
                x = left + 151 * k
                f.path([(x, top + 75), (x, top + 349)], GRID)
                f.label(x, top + 60, f"{k * 50}%", 14, MUTED, "mm")
            f.label(left + 404, top + 60, "双达标 / 成功", 14, MUTED, "mm")
        for i, (method, name) in enumerate(NAMES.items()):
            y = top + 89 + 31 * i
            f.label(46, y, name, 17, INK, bold=method in ("joint", "guard", "active"))
            for ri, robot in enumerate(ROBOTS):
                row = data[robot, domain, method]
                rate, ok = (float(row[k]) for k in ("within_pct", "success_pct"))
                left = 224 + 472 * ri
                f.rect(left, y - 6, 302, 12, "#EBF2F4", 3)
                f.rect(left, y - 6, 3.02 * rate, 12, GREEN, 3)
                x = left + 3.02 * ok
                f.rect(x - 6, y - 6, 12, 12, "white", 6)
                f.rect(x - 4, y - 4, 8, 8, BLUE, 4)
                f.label(left + 402, y, f"{rate:.1f} / {ok:.1f}", 16, INK, "mm", True)
    f.label(
        30,
        903,
        "双达标要求 XY ≤ 1 mm 且偏航误差 ≤ 1°。落座判据另行检查松爪后的几何、倾角与稳定性。",
        18,
        MUTED,
    )
    f.image.save(ac.OUT / "precision.png", optimize=True)


def domains(data):
    f = Figure(876)
    f.label(28, 36, "哪些工况最容易失去纠偏精度？", 29, bold=True)
    f.label(
        28,
        79,
        "每格为 24 条独立脚本中的双达标次数，数值越高颜色越深。每个平台的前四列共享脚本，后两列另取一批。",
        18,
        MUTED,
    )
    labels = ["常规", "光学扰动", "工件换色", "组合压力", "组合＋换色", "再加遮挡"]
    for j, (robot, platform) in enumerate(ROBOTS.items()):
        top = 112 + 365 * j
        f.rect(26, top, 1148, 350)
        f.label(48, top + 31, platform, 21, bold=True)
        f.path([(841, top + 14), (841, top + 331)], GRID, 2)
        for k, label in enumerate(labels):
            f.label(305 + k * 152 + (10 if k >= 4 else 0), top + 31, label, 17, INK, "mm", True)
        for i, (method, name) in enumerate(NAMES.items()):
            y = top + 72 + i * 31
            f.label(48, y, name, 16, INK, bold=method in ("joint", "guard", "active"))
            for k, domain in enumerate((*ev.bench.DOMAINS, *ev.CHALLENGE)):
                x = 305 + k * 152 + (10 if k >= 4 else 0)
                n = int(data[robot, domain, method]["within"])
                color = tuple(
                    round(a + (b - a) * n / 24)
                    for a, b in zip(ImageColor.getrgb("#EDF4F6"), ImageColor.getrgb("#005653"))
                )
                f.rect(x - 73, y - 14, 146, 28, color, 3)
                f.label(x, y, str(n), 17, "white" if n >= 15 else INK, "mm", True)
    f.label(30, 850, "短暂遮挡只覆盖第一张低位图像。控制器看不到遮挡标志或脚本编号。", 17, MUTED)
    f.image.save(ac.OUT / "conditions.png", optimize=True)


def cost(data):
    f = Figure(614)
    f.label(28, 36, "多看一次，要多等多久？", 30, bold=True)
    f.label(
        28,
        79,
        "四种主工况   /   每条色带代表 96 次仿真，右侧列出平均低位帧数、整轮仿真时间和双达标率。",
        18,
        MUTED,
    )
    colors = (GREEN, BLUE, "#D69134")
    for j, color in enumerate(colors):
        f.rect(682 + 160 * j, 28, 22, 17, color, 3)
        f.label(712 + 160 * j, 37, f"复查 {j + 1} 次", 17)
    for i, (robot, platform) in enumerate(ROBOTS.items()):
        top = 115 + i * 228
        f.rect(26, top, 1148, 214)
        f.label(48, top + 28, platform, 20, bold=True)
        for k, t in enumerate(("低位帧数", "仿真用时", "双达标率")):
            f.label(849 + k * 124, top + 27, t, 16, MUTED, "mm")
        for j, method in enumerate(("burst", "fixed", "motion", "active", "guard")):
            row = data[robot, "main", method]
            y = top + 61 + j * 32
            f.label(48, y, NAMES[method], 17)
            x = 219
            for k, color in enumerate(colors):
                n = int(row[f"n{k + 1}"])
                w = 544 * n / 96
                if n:
                    f.rect(x, y - 11, w, 22, color, 1)
                    if w > 27:
                        f.label(x + w / 2, y, str(n), 15, "white", "mm", True)
                x += w
            for k, val in enumerate(
                (
                    f"{float(row['mean_frames']):.2f}",
                    f"{float(row['mean_sim_s']):.2f} s",
                    f"{float(row['within_pct']):.1f}%",
                )
            ):
                f.label(849 + k * 124, y, val, 17, INK, "mm", True)
    f.label(
        30,
        589,
        "整轮用时包含抓取、视觉采样间隔、机械动作及落座检查，不含渲染或模型推理的计算耗时。",
        17,
        MUTED,
    )
    f.image.save(ac.OUT / "cost.png", optimize=True)


if __name__ == "__main__":
    data = {(r["robot"], r["domain"], r["method"]): r for r in ac.read("test_scores")}
    accuracy(data)
    domains(data)
    cost(data)
