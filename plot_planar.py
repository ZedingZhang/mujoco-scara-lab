"""Draw the planar study from logged outcomes only."""

from planar import DOMAINS, METHODS, OUT, ROBOTS, read
from plot_study import BLUE, GREEN, INK, MUTED, RED, Figure

NAMES = ("固定", "仅 X", "XY", "XY + 偏航", "加低位复查")


def performance():
    data = {(r["robot"], r["domain"], r["method"]): r for r in read("scores")}
    f = Figure(840)
    f.label(34, 42, "平面装配    /    纠正三个自由度后，哪些工况仍需要复查？", 28, bold=True)
    f.label(
        34,
        86,
        "中间四列为每 32 次的落座数。右侧为全部 128 次的松爪平均误差与双指标达标次数。",
        18,
        MUTED,
    )
    for j, robot in enumerate(ROBOTS):
        y = 121 + 340 * j
        color = BLUE if j == 0 else GREEN
        f.rect(24, y, 1152, 321)
        f.label(48, y + 37, ("SCARA", "SO-101")[j], 23, color, bold=True)
        for x, label in zip(
            (246, 342, 438, 534, 738, 914, 1086),
            ("常规", "大偏移", "漂移", "组合", "XY 距离", "偏航角", "双达标"),
        ):
            f.label(x, y + 37, label, 17, MUTED, "mm", True)
        for k, method in enumerate(METHODS):
            row = data[robot, "all", method]
            center = y + 87 + k * 51
            f.label(48, center, NAMES[k], 18, bold=k == 4)
            for i, dom in enumerate(DOMAINS):
                value = int(data[robot, dom, method]["ok"])
                shade = [int(color[a : a + 2], 16) for a in (1, 3, 5)]
                tint = tuple(round(252 + (n - 252) * (0.04 + 0.96 * value / 32)) for n in shade)
                x = 246 + 96 * i
                f.rect(x - 44, center - 19, 88, 38, tint, 5)
                f.label(x, center, str(value), 18, "white" if value >= 20 else INK, "mm", True)
            for x, field, scale, unit in [
                (660, "mean_xy_mm", 10, " mm"),
                (840, "mean_yaw_deg", 10, "°"),
            ]:
                val = float(row[field])
                f.rect(x, center + 10, 142, 5, "#E8EFF5", 2)
                f.rect(x, center + 10, 142 * val / scale, 5, color, 2)
                f.label(x, center - 7, f"{val:.3f}{unit}", 17)
            f.label(1086, center, row["within"] + " / 128", 18, color, "mm", True)
    f.label(
        34,
        807,
        "双达标要求开爪前平面距离 ≤ 1 mm 且偏航误差 ≤ 1°。实际落座另外检查最后 1 秒的包络、姿态和速度。",
        17,
        MUTED,
    )
    f.image.save(OUT / "performance.png", optimize=True)


def boundary():
    f = Figure(824)
    f.label(32, 40, "旋转与摩擦    /    当导轨难以带动工件转正时", 28, bold=True)
    f.label(
        32,
        83,
        "夹具中心固定，偏航角从 −36° 扫至 +36°，间隔 3°。每格为一次完整的松爪与落座判定。",
        18,
        MUTED,
    )
    for x, c, name in [(955, GREEN, "落座"), (1052, RED, "未落座")]:
        f.rect(x, 74, 18, 18, c, 4)
        f.label(x + 26, 83, name, 16)
    rows = read("yaw")
    for i, robot in enumerate(ROBOTS):
        top = 119 + i * 279
        f.rect(24, top, 1152, 262)
        f.label(49, top + 28, ("SCARA", "SO-101")[i], 20, bold=True)
        f.label(220, top + 28, "导轨 μ", 16, MUTED, "mm")
        f.label(1100, top + 28, "落座", 16, MUTED, "mm")
        for a in range(-36, 37, 6):
            f.label(310 + (a + 36) * 10, top + 28, f"{a}°", 15, MUTED, "mm")
        for j, mu in enumerate((0.5, 1.15)):
            for k, method in enumerate(("xy", "pose", "servo")):
                g = [
                    r
                    for r in rows
                    if r["robot"] == robot and r["method"] == method and float(r["mu"]) == mu
                ]
                y = top + 63 + 104 * j + 30 * k
                f.label(49, y, NAMES[k + 2], 16)
                f.label(220, y, str(mu), 16, MUTED, "mm")
                for r in g:
                    x = 310 + (float(r["initial_yaw"]) + 36) * 10
                    f.rect(x - 13, y - 12, 26, 24, GREEN if r["outcome"] == "ok" else RED, 4)
                f.label(1100, y, f"{sum(r['outcome'] == 'ok' for r in g)} / 25", 16, INK, "mm", True)
    f.rect(24, 676, 1152, 118, "#E1ECF6")
    f.label(50, 709, "额外验证    /    24 条新脚本，叠加高摩擦、平移、旋转和成像扰动", 19, bold=True)
    for i, robot in enumerate(ROBOTS):
        g = [r for r in read("heldout") if r["robot"] == robot]
        a, b = [sum(r["outcome"] == "ok" and r["method"] == m for r in g) for m in ("servo", "retry")]
        f.label(
            50 + 555 * i,
            757,
            f"{('SCARA', 'SO-101')[i]}     两次纠偏 {a}/24     →     上限触发重试 {b}/24",
            18,
            BLUE,
            bold=True,
        )
    f.image.save(OUT / "boundary.png", optimize=True)


if __name__ == "__main__":
    performance()
    boundary()
