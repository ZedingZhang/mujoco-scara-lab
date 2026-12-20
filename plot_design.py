"""Week 2 design and contact maps from the checked-in CSV files."""
import csv
from pathlib import Path

from plot_study import Figure, INK, GRID, MUTED, GREEN, BLUE, RED

OUT = Path(__file__).resolve().parent / "week2"
BASE = (4, 8)
ORANGE = "#B45309"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def design(row):
    return int(row["flare_mm"]), int(row["knee_mm"])


def cell(fig, x, y, w, h, count, border=None):
    colors = ("#F3F6F9", "#DDEEEB", "#B9E4DA", "#7CCFBB", "#369F91", "#07776C", "#035350")
    level = min(6, count//3)
    fig.rect(x, y, w, h, colors[level], 5)
    if border:
        fig.draw.rounded_rectangle([v*2 for v in (x, y, x+w, y+h)], 10, outline=border, width=6)
    fig.label(x+w/2, y+h/2-1, str(count), 20, "white" if level >= 4 else INK, "mm", True)


def profile(fig, left, dims, name, color):
    f, k = dims
    fig.rect(left, 106, 560, 257)
    fig.label(left+22, 137, name, 23, color, bold=True)
    fig.label(left+538, 138, f"单侧外扩 {f} mm   /   转折高度 {k} mm", 18, MUTED, "rm")
    x, y = left+280, 316
    for sign in (-1, 1):
        points = [(16, 0), (32, 0), (32, 18), (16+f, 18), (16, k)]
        fig.path([(x+sign*a*7, y-b*7) for a, b in points], "#6B8396", 2, "#D7E4EB")
        fig.path([(x+sign*(16+f)*7, y-126), (x+sign*112, y-k*7)], color, 4)
    fig.path([(x-224, y), (x+224, y)], MUTED, 2)
    for a, b, v, text in [(16+f, 7, 206, f"入口 {32+2*f} mm"), (16, 7, 299, "槽底 32 mm")]:
        half = a*b-12
        for sign in (-1, 1):
            fig.path([(x+sign*63, v), (x+sign*half, v)], MUTED)
            fig.path([(x+sign*(half-6), v-4), (x+sign*half, v), (x+sign*(half-6), v+4)], MUTED, 2)
        fig.label(x, v, text, 18, INK, "mm")
    fig.label(x, 338, f"斜面垂直落差 {18-k} mm", 18, color, "mm", True)


def geometry(rank, selected):
    fig = Figure(890)
    fig.label(30, 40, "槽底宽度不变，入口怎样设计？", 32, bold=True)
    fig.label(30, 80, "XZ 截面等比例绘制   /   导轨总高 18 mm，工件宽 30 mm，理论单侧间隙 1 mm", 20, MUTED)
    profile(fig, 30, BASE, "A   原结构", BLUE)
    profile(fig, 610, selected, "B   筛选方案", ORANGE)
    fig.label(30, 406, "每 21 个夹具偏移中，成功落座的个数", 24, bold=True)
    fig.label(1170, 406, "横轴为单侧外扩，纵轴为转折高度（mm）", 18, MUTED, "rm")
    for i, mu in enumerate((.3, .5, .7)):
        x = 30+i*385
        fig.rect(x, 443, 370, 375)
        fig.label(x+185, 473, f"导轨 μ = {mu}", 21, INK, "mm", True)
        for j, f in enumerate((2, 4, 6, 8, 10, 12)):
            fig.label(x+76+j*49, 516, str(f), 18, MUTED, "mm", True)
        for j, k in enumerate((4, 6, 8, 10, 12, 14)):
            fig.label(x+27, 554+j*44, str(k), 18, MUTED, "mm")
            for col, f in enumerate((2, 4, 6, 8, 10, 12)):
                value = int(rank[f, k][f"ok_mu_{mu}"])
                border = {BASE: BLUE, selected: ORANGE}.get((f, k))
                cell(fig, x+54+col*49, 534+j*44, 44, 40, value, border)
    fig.label(600, 852, "蓝框为原结构，橙框为筛选方案。三图共用色阶，深色表示落座数更多。台面 μ 固定为 0.5。", 18, MUTED, "mm")
    fig.image.save(OUT / "geometry.png", optimize=True)


def comparison(selected):
    v, friction = read("validation"), read("friction")
    fig = Figure(827)
    fig.label(32, 42, "半毫米偏移复测与摩擦交叉实验", 32, bold=True)
    fig.label(32, 86, "上图固定台面 μ = 0.5，合并三个放料高度。下图固定放料高度 28 mm，独立改变两处摩擦。步长均为 0.25 ms。", 18, MUTED)
    fig.rect(30, 124, 1140, 270)
    fig.label(56, 158, "留出工况  /  落座率", 22, bold=True)
    for x, name, color in [(787, "A  原结构", BLUE), (961, "B  筛选方案", ORANGE)]:
        fig.rect(x, 150, 18, 18, color, 4)
        fig.label(x+26, 158, name, 18, color, bold=True)
    for j, mu in enumerate((.4, .6, None)):
        y = 219+64*j
        fig.label(58, y, f"导轨 μ = {mu}" if mu else "合计", 19, bold=True)
        for dy, dims, color in [(-13, BASE, BLUE), (13, selected, ORANGE)]:
            group = [r for r in v if design(r) == dims and float(r["dt_ms"]) == .25 and
                     (mu is None or float(r["rail_mu"]) == mu)]
            ok = sum(r["outcome"] == "ok" for r in group)
            frac = ok/len(group)
            fig.rect(227, y+dy-9, 687, 18, "#EDF2F6", 4)
            fig.rect(227, y+dy-9, 687*frac, 18, color, 4)
            fig.label(1123, y+dy, f"{ok} / {len(group)}     {frac:.0%}", 18, color, "rm", True)
    fig.label(30, 439, "每 20 个半毫米偏移中的落座数", 23, bold=True)
    fig.label(1168, 440, "横轴为台面 μ，纵轴为导轨 μ", 19, MUTED, "rm")
    for i, (dims, title) in enumerate([(BASE, "A   原结构"), (selected, "B   筛选方案"), (None, "B − A   落座数变化")]):
        left = 30+i*385
        fig.rect(left, 476, 370, 278)
        fig.label(left+185, 509, title, 21, [BLUE, ORANGE, INK][i], "mm", True)
        for j, mu in enumerate((.3, .5, .7)):
            fig.label(left+112+j*91, 551, str(mu), 18, MUTED, "mm", True)
            fig.label(left+36, 591+j*53, str(mu), 18, MUTED, "mm")
        for j, a in enumerate((.3, .5, .7)):
            for k, b in enumerate((.3, .5, .7)):
                group = [r for r in friction if float(r["rail_mu"]) == a and float(r["table_mu"]) == b]
                counts = {d: sum(r["outcome"] == "ok" for r in group if design(r) == d)
                          for d in (BASE, selected)}
                x, y = left+70+91*k, 568+53*j
                if dims:
                    cell(fig, x, y, 84, 46, counts[dims])
                else:
                    diff = counts[selected]-counts[BASE]
                    fig.rect(x, y, 84, 46, "#D7F1E9" if diff > 0 else "#FCE1D8" if diff < 0 else GRID, 5)
                    fig.label(x+42, y+22, f"{diff:+}", 21, GREEN if diff > 0 else RED if diff < 0 else INK, "mm", True)
    fig.label(600, 791, "当台面 μ = 0.7 且导轨 μ ≥ 0.5 时，筛选方案在这两组测试中各少落座 2 次。", 19, MUTED, "mm")
    fig.image.save(OUT / "validation.png", optimize=True)


if __name__ == "__main__":
    ranked = read("ranking")
    chosen = design(ranked[0])
    geometry({design(r): r for r in ranked}, chosen)
    comparison(chosen)
