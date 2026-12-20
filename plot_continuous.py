"""Render the continuous action comparison and release errors from measured trials."""

from continuous_data import OUT, read
from plot_study import BLUE, GREEN, GRID, INK, MUTED, RED, Figure

ARMS = {"scara": "SCARA", "so101": "SO-101"}
NAMES = {
    "discrete": "固定坐标",
    "direct": "直接回归",
    "spatial": "空间加权",
    "hard": "选槽＋局部回归",
}


def precision():
    rows = {(r["robot"], r["split"], r["method"]): r for r in read("scores")}
    f = Figure(754)
    f.label(30, 40, "落座和精确松爪，差距有多大？", 29, bold=True)
    for i, (color, name) in enumerate(
        [(BLUE, "退爪后稳定落座"), (GREEN, "松爪前 XY ≤ 1 mm 且偏航 ≤ 1°")]
    ):
        x = 626 + 215 * i
        f.rect(x, 34, 24, 12, color, 3)
        f.label(x + 34, 40, name, 18, color, bold=True)
    for j, (robot, arm) in enumerate(ARMS.items()):
        x = 25 + j * 584
        for k, (split, group) in enumerate([("test", "常规扰动"), ("shift", "扩大旋转＋成像退化")]):
            y = 84 + 304 * k
            f.rect(x, y, 566, 288)
            f.label(x + 20, y + 30, arm + "   /   " + group, 21, bold=True)
            for pct in [0, 50, 100]:
                a = x + 168 + pct * 3
                f.label(a, y + 54, f"{pct}%", 14, MUTED, "mm")
                f.path([(a, y + 68), (a, y + 270)], GRID)
            for i, (m, label) in enumerate(NAMES.items()):
                r = rows[robot, split, m]
                b = y + 90 + i * 52
                f.label(x + 20, b, label, 18, INK, bold=m == "hard")
                for key, offset, color in [("success_pct", -10, BLUE), ("within_pct", 10, GREEN)]:
                    v = float(r[key])
                    if v:
                        f.rect(x + 168, b + offset - 6, v * 3, 12, color, 2)
                    f.label(x + 542, b + offset, f"{v:.1f}%", 16, color, "rm", True)
    f.label(
        30,
        717,
        "每格 32 张留出工位图 × 每图 4 条指令。两台机械臂使用配对场景，所有方法在同一抓取状态开始。",
        18,
        MUTED,
    )
    f.image.save(OUT / "precision.png", optimize=True)


def feedback():
    f = Figure(690)
    f.label(30, 38, "加入航点偏差后，工件离指定槽还差多少？", 28, bold=True)
    f.label(
        30,
        83,
        "选槽＋局部回归   /   每个点代表一次松爪。右图增加关节反馈，绿色区域为双达标范围。",
        18,
        MUTED,
    )
    raw = read("hard_encoder")
    for j, (m, label) in enumerate(
        [("hard_offset", "偏移后直接松爪"), ("hard_encoder", "读取编码器并纠偏")]
    ):
        x = 25 + 584 * j
        f.rect(x, 112, 566, 504)
        rows = [r for r in raw if r["method"] == m]
        ok = sum(int(r["within"]) for r in rows)
        f.label(x + 22, 148, label, 22, bold=True)
        f.label(x + 542, 148, f"{ok} / {len(rows)} 双达标", 20, GREEN if j else RED, "rm", True)
        f.label(x + 24, 195, "偏航绝对误差 (°)", 16, MUTED)
        left, bottom = x + 69, 535
        f.rect(left, bottom - 62, 90, 62, "#CAF0DD", 0)
        for i in range(6):
            a, b = left + i * 90, bottom - i * 62
            f.path([(a, bottom - 310), (a, bottom)], GRID)
            f.path([(left, b), (left + 450, b)], GRID)
            f.label(a, bottom + 18, str(i), 15, MUTED, "mm")
            f.label(left - 14, b, str(i), 15, MUTED, "rm")
        f.path([(left, bottom - 62), (left + 90, bottom - 62), (left + 90, bottom)], GREEN, 2)
        f.label(left + 225, 585, "XY 距离 (mm)", 18, MUTED, "mm")
        outside = 0
        for r in rows:
            dx, dy = float(r["xy_mm"]), float(r["yaw_deg"])
            if max(dx, dy) > 5:
                outside += 1
                continue
            f.rect(
                left + 90 * dx - 2,
                bottom - 62 * dy - 2,
                4,
                4,
                BLUE if r["robot"] == "scara" else "#DB7024",
                2,
            )
        f.label(x + 542, 195, f"超出坐标范围 {outside} 次", 16, MUTED, "rm")
    for j, (arm, c) in enumerate([("SCARA", BLUE), ("SO-101", "#DB7024")]):
        f.rect(30 + 135 * j, 646, 13, 13, c, 7)
        f.label(53 + 135 * j, 652, arm, 18, c, bold=True)
    f.label(
        320,
        652,
        "图外样本仍计入分母。编码器只能反馈末端位置，无法判断模型选的槽是否正确。",
        18,
        MUTED,
    )
    f.image.save(OUT / "feedback.png", optimize=True)


if __name__ == "__main__":
    precision()
    feedback()
