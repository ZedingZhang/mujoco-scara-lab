"""Draw transfer and generalization comparisons from the published rollouts."""

from PIL import ImageColor

import adapt_data as ad
from plot_study import BLUE, GREEN, GRID, INK, MUTED, RED, Figure

METHODS = {
    "zero": ("零样本", INK),
    "full": ("全量微调", RED),
    "frozen": ("冻结编码器", BLUE),
    "joint": ("双平台联合", GREEN),
}
PLATFORMS = {"so101": "SO-101  ·  目标平台", "scara": "SCARA  ·  原平台"}


def lookup():
    return {
        (r["robot"], r["domain"], r["method"], int(r["budget"])): r
        for name in ("scores", "heldout_scores")
        for r in ad.read(name)
        if name == "scores" or r["domain"] == "combined"
    }


def learning(data):
    f = Figure(820)
    f.label(30, 37, "多少条 SO-101 示范，能让同一个模型适应两台机械臂？", 29, bold=True)
    f.label(30, 83, "横轴为示范条数，按档位等距排列。每档取三组均值。", 17, MUTED)
    for j, (name, color) in enumerate(METHODS.values()):
        x = 575 + 148 * j
        if j:
            f.path([(x, 83), (x + 27, 83)], color, 3)
            f.rect(x + 9, 78, 10, 10, color, 5)
        else:
            for a in (0, 17):
                f.path([(x + a, 83), (x + a + 10, 83)], color, 2)
        f.label(x + 35, 83, name, 17, color, bold=True)
    for i, (robot, platform) in enumerate(PLATFORMS.items()):
        for j, (metric, label) in enumerate(
            (("success_pct", "装配成功率"), ("within_pct", "松爪双达标率"))
        ):
            left, top = 26 + j * 582, 116 + i * 325
            f.rect(left, top, 566, 310)
            f.label(left + 22, top + 29, platform, 20, bold=True)
            f.label(left + 544, top + 29, label, 19, MUTED, "rm")

            def y(val, top=top):
                return top + 261 - 1.93 * float(val)

            x0 = left + 78
            for pct in (0, 25, 50, 75, 100):
                f.path([(x0, y(pct)), (x0 + 452, y(pct))], GRID)
                f.label(x0 - 12, y(pct), str(pct) + "%", 15, MUTED, "rm")
            for k, budget in enumerate(ad.BUDGETS):
                f.label(x0 + 18 + k * 138, top + 286, str(budget), 16, MUTED, "mm")
            for method, (_, color) in METHODS.items():
                if method == "zero":
                    value = data[robot, "all", method, 0][metric]
                    for a in range(0, 450, 18):
                        f.path([(x0 + a, y(value)), (x0 + a + 11, y(value))], color, 2)
                else:
                    points = [
                        (x0 + 18 + k * 138, y(data[robot, "all", method, b][metric]))
                        for k, b in enumerate(ad.BUDGETS)
                    ]
                    f.path(points, color, 3)
                    for x, yy in points:
                        f.rect(x - 5, yy - 5, 10, 10, color, 5)
    f.label(
        30,
        788,
        "每个模型在每台机械臂上运行 12 条脚本 × 4 种工况。双达标要求松爪时 XY 距离 ≤ 1 mm 且偏航误差 ≤ 1°。",
        18,
        MUTED,
    )
    f.image.save(ad.OUT / "transfer.png", optimize=True)


def generalization(data):
    f = Figure(754)
    f.label(30, 36, "扰动叠加后，哪种策略仍能稳定落座？", 29, bold=True)
    f.label(
        30,
        82,
        "每格为装配成功率。微调与联合训练均使用 200 条 SO-101 示范，零样本直接使用第十周权重。",
        18,
        MUTED,
    )
    domains = {
        "clean": "常规",
        "optics": "光学扰动",
        "amber": "工件换色",
        "stress": "大偏移等组合",
        "combined": "追加组合换色",
    }
    for i, (robot, platform) in enumerate(PLATFORMS.items()):
        top = 112 + 284 * i
        f.rect(26, top, 1148, 268)
        f.label(50, top + 33, platform, 20, bold=True)
        for j, label in enumerate(domains.values()):
            f.label(330 + 184 * j + (16 if j == 4 else 0), top + 33, label, 18, INK, "mm", True)
        for k, (method, (name, color)) in enumerate(METHODS.items()):
            y = top + 84 + k * 50
            f.label(50, y, name, 19, color, bold=True)
            for j, domain in enumerate(domains):
                x = 330 + 184 * j + (16 if j == 4 else 0)
                row = data[robot, domain, method, 0 if method == "zero" else 200]
                val = float(row["success_pct"])
                tint = tuple(
                    round(a + (b - a) * val / 100)
                    for a, b in zip(ImageColor.getrgb("#eff4f6"), ImageColor.getrgb("#005c56"))
                )
                f.rect(x - 89, y - 22, 178, 44, tint, 5)
                f.label(x, y, f"{val:.1f}%", 20, "white" if val >= 61 else INK, "mm", True)
        f.path([(974, top + 15), (974, top + 250)], GRID, 2)
    f.label(
        30, 697, "前四列各 12 条脚本。第四列同时加大初始偏移、改变成像并提高槽壁摩擦。", 17, MUTED
    )
    f.label(
        30,
        727,
        "末列在第四列基础上再改变工件颜色，使用 24 条全新脚本。两台机械臂使用相同扰动。",
        17,
        MUTED,
    )
    f.image.save(ad.OUT / "domains.png", optimize=True)


def accuracy():
    runs = ad.read("runs")
    f = Figure(596)
    f.label(30, 37, "松爪前，偏差来自平移还是旋转？", 29, bold=True)
    f.label(30, 85, "200 条示范与零样本对照", 18, MUTED)
    palette = (GREEN, "#E8AB4C", BLUE, "#CCD7E2")
    for i, label in enumerate(("两项都达标", "只有偏航超限", "只有 XY 超限", "两项都超限")):
        x = 389 + i * 198
        f.rect(x, 76, 20, 20, palette[i], 4)
        f.label(x + 30, 85, label, 18)
    for i, (robot, platform) in enumerate(PLATFORMS.items()):
        top = 114 + i * 220
        f.rect(26, top, 1148, 208)
        f.label(46, top + 29, platform, 20, bold=True)
        f.label(1150, top + 29, "XY 达标     偏航达标", 16, MUTED, "rm")
        for j, (method, (name, _)) in enumerate(METHODS.items()):
            group = [
                r
                for r in runs
                if r["robot"] == robot and r["method"] == method and r["budget"] in ("0", "200")
            ]
            counts = [0] * 4
            for r in group:
                counts[2 * (float(r["xy_mm"]) > 1) + (float(r["yaw_deg"]) > 1)] += 1
            print(robot, method, counts)
            y = top + 65 + j * 39
            f.label(46, y, name, 17, bold=True)
            x = 177
            for k, n in enumerate(counts):
                w = 770 * n / len(group)
                if w:
                    f.rect(x, y - 14, w, 28, palette[k], 0)
                    if w >= 56:
                        f.label(
                            x + w / 2,
                            y,
                            f"{100 * n / len(group):.1f}%",
                            15,
                            "white" if k in (0, 2) else INK,
                            "mm",
                            True,
                        )
                x += w
            for k, n in enumerate((counts[0] + counts[1], counts[0] + counts[2])):
                f.label(1050 + k * 98, y, f"{100 * n / len(group):.1f}%", 17, INK, "rm", True)
    f.label(
        30,
        567,
        "按每次松爪的误差分类。XY 上限为 1 mm，偏航上限为 1°。右侧分别统计两个指标的达标率。",
        17,
        MUTED,
    )
    f.image.save(ad.OUT / "accuracy.png", optimize=True)


if __name__ == "__main__":
    scores = lookup()
    learning(scores)
    generalization(scores)
    accuracy()
