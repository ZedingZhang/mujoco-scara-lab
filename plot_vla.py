"""Figures for the four-action benchmark. Uses saved scores only."""

from plot_study import BLUE, GREEN, GRID, INK, MUTED, Figure
from vla_cell import OUT
from vla_physics import read


def compare():
    rows = {(r["robot"], r["method"]): r for r in read("scores") if r["condition"] == "all"}
    f = Figure(568)
    f.label(30, 37, "只在 SCARA 上训练，换到 SO-101 还能听懂指令吗？", 28, bold=True)
    f.label(
        30,
        83,
        "测试包含未见颜色排列、两种新英文表达及成像扰动。每个平台 48 帧 × 3 种表达 × 4 种目标。",
        18,
        MUTED,
    )
    for i, (robot, title) in enumerate((("scara", "SCARA"), ("so101", "SO-101"))):
        top = 118
        left = 26 + 582 * i
        f.rect(left, top, 565, 375)
        f.label(left + 24, top + 32, title, 23, bold=True)
        f.label(left + 538, top + 32, "选对目标   /   四条全对", 16, MUTED, "rm")
        x = left + 144
        for k in range(5):
            xx = x + k * 70
            f.path([(xx, top + 84), (xx, top + 348)], GRID)
            f.label(xx, top + 67, f"{k * 25}%", 14, MUTED, "mm")
        for j, (key, name) in enumerate(
            [
                ("zero", "零样本"),
                ("probe", "线性探针"),
                ("lora", "LoRA"),
                ("blind", "移除图像"),
                ("silent", "移除颜色词"),
            ]
        ):
            r = rows[robot, key]
            y = top + 111 + 53 * j
            f.label(left + 21, y, name, 17, INK, bold=key == "lora")
            for k, field in enumerate(("accuracy", "all_four_pct")):
                val = float(r[field])
                color = GREEN if k == 0 else BLUE
                if val > 0:
                    f.rect(x, y - 13 + 16 * k, 2.8 * val, 10, color, 3)
                f.label(left + 527, y - 8 + 17 * k, f"{val:.1f}%", 14, color, "rm", True)
    f.label(
        30,
        531,
        "绿色为每条指令的选槽准确率。蓝色要求同一张图、同一句式下更换四个目标颜色时，四次选择全部正确。",
        17,
        MUTED,
    )
    f.image.save(OUT / "grounding.png", optimize=True)


def transfer():
    rows = {
        (r["model"], r["robot"], r["kind"]): 100 * int(r["correct"]) / int(r["n"])
        for r in read("bilingual_scores")
    }
    f = Figure(612)
    f.label(30, 36, "加入中文示范后，模型能否区分目标色和干扰色？", 28, bold=True)
    f.label(
        30,
        84,
        "每类每平台 192 条请求。相同图像与指令配对，比较中英混合训练前后的选槽准确率。",
        18,
        MUTED,
    )
    for j, (method, name, color) in enumerate(
        [("contrast", "英文阶段", BLUE), ("bilingual", "双语阶段", GREEN)]
    ):
        x = 870 + 150 * j
        f.rect(x, 30, 18, 14, color, 3)
        f.label(x + 25, 37, name, 17, color, bold=True)
    labels = {
        "single": "英文单色",
        "first": "英文目标在前",
        "last": "英文目标在后",
        "chinese": "中文单色",
        "zh_novel": "中文换说法",
        "zh_first": "中文目标在前",
        "zh_last": "中文目标在后",
    }
    for i, (robot, title) in enumerate((("scara", "SCARA"), ("so101", "SO-101"))):
        l = 25 + i * 584
        f.rect(l, 116, 566, 425)
        f.label(l + 22, 148, title, 22, bold=True)
        for k in range(5):
            x = l + 156 + 77 * k
            f.path([(x, 201), (x, 522)], GRID)
            f.label(x, 184, f"{25 * k}%", 14, MUTED, "mm")
        for j, (key, label) in enumerate(labels.items()):
            y = 222 + 46 * j
            f.label(l + 22, y, label, 17)
            if j == 3:
                f.path([(l + 18, y - 23), (l + 545, y - 23)], MUTED)
            for k, (stage, color) in enumerate((("contrast", BLUE), ("bilingual", GREEN))):
                val = rows[stage, robot, key]
                f.rect(l + 156, y - 13 + k * 16, 3.08 * val, 10, color, 2)
                f.label(l + 538, y - 8 + k * 16, f"{val:.1f}%", 14, color, "rm", True)
    f.label(
        30,
        576,
        "“目标在前”指先说要放的颜色，再排除另一色。“目标在后”指先排除干扰色，再说目标色。",
        17,
        MUTED,
    )
    f.image.save(OUT / "language.png", optimize=True)


if __name__ == "__main__":
    compare()
    transfer()
