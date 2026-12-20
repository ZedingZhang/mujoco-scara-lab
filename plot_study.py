"""Draw the week-one figures from measured CSV data, without starting MuJoCo."""
import csv
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "week1"
FONT = Path("/usr/share/fonts/opentype/noto")
INK, MUTED, GRID = "#142E43", "#435D72", "#DCE6ED"
BLUE, RED, GREEN = "#4059B9", "#B24226", "#00786B"
COLORS = {1.: RED, .5: BLUE, .25: GREEN}
S = 2


def rows(name):
    with (OUT / (name+".csv")).open() as f:
        return [{k: v if k in ("mode", "outcome", "original") or v == "" else float(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT / f"NotoSansCJK-{weight}.ttc"), size*S, index=2)


class Figure:
    def __init__(self, height):
        self.image = Image.new("RGB", (1200*S, height*S), "#F2F6F9")
        self.draw = ImageDraw.Draw(self.image)

    def label(self, x, y, text, size=19, color=INK, anchor="lm", bold=False):
        self.draw.text((x*S, y*S), text, font=font(size, bold), fill=color, anchor=anchor)

    def rect(self, x, y, w, h, color="white", radius=10):
        self.draw.rounded_rectangle((x*S, y*S, (x+w)*S, (y+h)*S), radius*S, fill=color)

    def path(self, points, color, width=1, fill=None):
        xy = [(x*S, y*S) for x, y in points]
        if fill:
            self.draw.polygon(xy, fill=fill)
            xy.append(xy[0])
        self.draw.line(xy, fill=color, width=width*S, joint="curve")

    def save(self, name):
        self.image.save(OUT / (name+".png"), optimize=True)


def section(fig, left, row):
    """XZ section at the measured pose, in mm; positive angle lifts the right edge."""
    dt, z, angle = row["dt_ms"], row["z_mm"], row["angle_deg"]
    fig.rect(left, 110, 560, 302)
    fig.label(left+24, 142, f"{dt:g} ms   ·   " + ("倾斜卡住" if z > 8 else "已落平"),
              23, COLORS[dt], bold=True)
    fig.label(left+536, 142, f"中心高 {z:.2f} mm    倾角 {abs(angle):.1f}°", 18, MUTED, "rm")

    def xy(x, h):
        return left+280+x*8, 356-h*8

    fig.rect(left+20, 356, 520, 12, "#647C8E", 2)
    for side in (-1, 1):
        rail = [(16, 0), (32, 0), (32, 18), (20, 18), (16, 8)]
        fig.path([xy(x*side, h) for x, h in rail], "#436583", 2, "#B9CFDF")
    a = math.radians(angle)
    box = [xy(row["x_mm"]+x*math.cos(a)-y*math.sin(a), z+x*math.sin(a)+y*math.cos(a))
           for x, y in [(-15, -6), (15, -6), (15, 6), (-15, 6)]]
    fig.path(box, "#994718", 2, "#F5A963")
    for x in range(left+25, left+530, 12):
        fig.path([(x, 292), (x+7, 292)], INK)
    fig.label(left+38, 277, "8 mm", 16, INK, bold=True)
    x, y = min(box[:2], key=lambda point: point[1])
    fig.rect(x-6, y-6, 12, 12, INK, 6)
    height = row["high_edge_mm"]
    value = "约 0" if abs(height) < .005 else f"{height:.2f}"
    fig.label(left+280, 387, f"底面较高一端   {value} mm", 19, INK, "mm")


def profiles():
    data = rows("traces")
    fig = Figure(905)
    fig.label(32, 40, "工件能否滑过导轨的 8 mm 转折点？", 32, bold=True)
    fig.label(33, 81, "固定坐标，夹具偏移 −5 mm   /   松爪指令后 340 ms 的 XZ 截面，按仿真位姿绘制", 20, MUTED)
    for left, dt in [(30, 1.), (610, .25)]:
        row, = [r for r in data if r["mode"] == "fixed" and r["offset_mm"] == -5
                and r["dt_ms"] == dt and r["ms"] == 340]
        section(fig, left, row)

    fig.label(32, 458, "底面较高一端距台面的高度（mm）", 24, bold=True)
    for j, (dt, color) in enumerate(COLORS.items()):
        x = 730+146*j
        fig.path([(x, 458), (x+32, 458)], color, 4)
        fig.label(x+41, 458, f"{dt:g} ms", 20, color, bold=True)

    cases = [("fixed", -5, "固定坐标  ·  −5 mm"),
             ("fixed", -4, "固定坐标  ·  −4 mm"),
             ("bias", -5, "视觉偏差 +3 mm  ·  −5 mm")]
    for i, (mode, offset, title) in enumerate(cases):
        left = 30+i*385
        fig.rect(left, 492, 370, 322)
        fig.label(left+185, 524, title, 21, INK, "mm", True)

        def xy(t, h):
            return left+44+(t-115)*305/235, 761-h*12

        for h in (0, 4, 8, 12, 16):
            x, y = xy(115, h)
            fig.label(x-10, y, str(h), 16, MUTED, "rm")
            if h == 8:
                for j in range(0, 300, 10):
                    fig.path([(x+j, y), (x+j+6, y)], INK)
            else:
                fig.path([(x, y), xy(350, h)], GRID)
        for t in (120, 170, 220, 270, 320):
            x, y = xy(t, 0)
            fig.label(x, y+25, str(t), 16, MUTED, "mm")
        for dt, color in COLORS.items():
            series = [r for r in data if r["mode"] == mode and r["offset_mm"] == offset
                      and r["dt_ms"] == dt and r["ms"] >= 115]
            fig.path([xy(r["ms"], r["high_edge_mm"]) for r in series], color, 3)
    fig.label(600, 842, "松爪指令后的时间（ms）", 19, INK, "mm", True)
    fig.label(600, 877, "虚线为斜面与直壁的交界。正偏移的两组高度曲线与对应负偏移近似重合，见原始数据。", 18, MUTED, "mm")
    fig.save("contact")


def matrix():
    runs, branches = rows("runs"), rows("branches")
    cols = [("fixed", -5), ("fixed", -4), ("fixed", 4), ("fixed", 5), ("bias", -5)]
    fig = Figure(732)
    fig.label(35, 43, "在同一时刻复制状态，只改变一个参数", 32, bold=True)
    fig.label(35, 88, "每列从对应工况的 1 ms 轨迹出发。每一行都是独立续跑，控制周期始终为 5 ms。", 20, MUTED)
    fig.rect(30, 121, 1140, 524)
    fig.label(57, 164, "续跑条件", 21, bold=True)
    for i, (mode, offset) in enumerate(cols):
        x = 472+126*i
        fig.label(x, 148, "固定坐标" if mode == "fixed" else "视觉 + 偏差", 17, MUTED, "mm")
        fig.label(x, 176, f"{offset:+d} mm", 20, INK, "mm", True)
    fig.label(1100, 164, "落座数", 19, INK, "mm", True)

    def line(y, label, group):
        fig.label(55, y, label, 20)
        count = 0
        for i, (mode, offset) in enumerate(cols):
            r, = [r for r in group if r["mode"] == mode and r["offset_mm"] == offset]
            ok = r["outcome"] == "ok"
            count += ok
            x = 472+126*i
            fig.rect(x-58, y-23, 116, 46, "#D8F3ED" if ok else "#FCE7DE", 6)
            fig.label(x, y, "落座" if ok else "卡住", 19, GREEN if ok else RED, "mm", True)
        fig.label(1100, y, f"{count} / 5", 21, INK, "mm", True)

    line(228, "基准    全程 1 ms，μ = 0.5",
         [r for r in runs if r["release_z_cmd_mm"] == 28 and r["dt_ms"] == 1])
    for i, (at, dt, mu) in enumerate([(75, .25, .5), (140, .25, .5), (200, .25, .5),
                                      (200, 1, .3), (200, 1, .7)]):
        change = f"步长改为 {dt:g} ms" if dt != 1 else f"摩擦系数改为 {mu}"
        line(287+56*i, f"{at:>3} ms    {change}",
             [r for r in branches if r["dt_ms"] == 1 and r["fork_ms"] == at
              and r["new_dt_ms"] == dt and r["mu"] == mu])
    fig.path([(55, 548), (1145, 548)], GRID)
    line(593, "参考    全程 0.25 ms，μ = 0.5",
         [r for r in runs if r["release_z_cmd_mm"] == 28 and r["dt_ms"] == .25])
    fig.label(38, 683, "列标题为夹具偏移量。摩擦实验同时调整工件、台面和导轨的滑动摩擦系数，夹指参数保持不变。", 19, MUTED)
    fig.save("branches")


if __name__ == "__main__":
    profiles()
    matrix()
