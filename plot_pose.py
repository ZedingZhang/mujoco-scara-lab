"""Visualize actual training inputs, validation curves and assembly results."""

import json
import math

import numpy as np
import torch
from PIL import Image

from plot_study import BLUE, GREEN, GRID, INK, MUTED, RED, Figure
from pose_demos import OUT, crop, episode, p, prepare, read, render
from pose_eval import DOMAINS, METHODS
from pose_train import VARIANTS, masks

NAMES = ("带标记专家", "轮廓拟合", "基础 RGB", "增强 RGB", "掩膜 CNN")
COLORS = (RED, BLUE, GREEN)


def learning():
    f = Figure(825)
    f.label(32, 37, "从四个贴标到无标记视觉    /    SCARA 示范与 CNN 训练", 28, bold=True)
    m, shot = prepare("scara")
    pose, drift = episode(0)
    a = p.Branch(m, "scara", shot, pose)
    with p.mj.Renderer(m, 480, 640) as v:
        high = p.estimate(render(m, a.d, v, marked=True), 83)
        a.move(120, pose=p.command("servo", p.ZERO, high), wait=40)
        a.move(168, z=28, slot=pose + drift, wait=32)
        marked = render(m, a.d, v, marked=True)
        rgb = render(m, a.d, v)
    label = p.estimate(marked, 28)
    f.label(
        32,
        83,
        f"轨迹 0，下降后的专家输出     ΔX  {label[0]:+.2f} mm      ΔY  {label[1]:+.2f} mm      Δψ  {label[2]:+.2f}°",
        18,
        MUTED,
    )
    small = crop(rgb)
    mask = masks(torch.tensor(small).permute(2, 0, 1)[None].float() / 255)[0]
    coded = np.stack((mask[0].numpy(), mask[1].numpy(), mask[1].numpy()), -1)
    for i, (img, title) in enumerate(
        zip(
            (marked[16:464, 96:544], rgb[16:464, 96:544], small, (coded * 255).astype("uint8")),
            ("专家视图", "隐藏贴标后重新渲染", "学生输入 112 × 112", "颜色掩膜示意"),
            strict=True,
        )
    ):
        x = 32 + 288 * i
        f.image.paste(Image.fromarray(img).resize((542, 542)), (x * 2, 220))
        f.label(x + 135, 408, title, 18, INK, "mm", True)
    curves = read("training")
    info = json.loads((OUT / "training.json").read_text())
    for i in range(3):
        f.path([(298 + 209 * i, 456), (337 + 209 * i, 456)], COLORS[i], 4)
        f.label(348 + 209 * i, 455, NAMES[i + 2], 18)
    for j, (field, title) in enumerate(
        (("xy_mm", "XY 距离误差  /  mm"), ("yaw_deg", "偏航角绝对误差  /  °"))
    ):
        x = 26 + 581 * j
        f.rect(x, 491, 565, 272)
        f.label(x + 24, 518, title, 19, bold=True)

        def y(v):
            return 718 - 84 * (math.log10(v) + 1)

        for val in [0.1, 0.3, 1, 3, 10]:
            f.path([(x + 63, y(val)), (x + 537, y(val))], GRID)
            f.label(x + 52, y(val), str(val), 14, MUTED, "rm")
        for k in (1, 17, 33, 49, 65):
            f.label(x + 63 + (k - 1) * 7.4, 740, str(k), 14, MUTED, "mm")
        for variant, c in zip(VARIANTS, COLORS, strict=True):
            points = [
                (x + 63 + (int(r["epoch"]) - 1) * 7.4, y(float(r[field])))
                for r in curves
                if r["variant"] == variant
            ]
            f.path(points, c, 2)
            xx, yy = points[int(info[variant]["epoch"]) - 1]
            f.rect(xx - 4, yy - 4, 8, 8, c, 4)
    f.label(
        32,
        795,
        "横轴为训练轮次，纵轴为对数刻度。圆点表示所选权重。误差以专家标签为参照，装配效果另做闭环评测。",
        17,
        MUTED,
    )
    f.image.save(OUT / "learning.png", optimize=True)


def comparison():
    scores = {(r["robot"], r["domain"], r["method"]): r for r in read("scores")}
    f = Figure(841)
    f.label(34, 40, "三自由度装配    /    换一台机械臂后，纠偏效果如何？", 28, bold=True)
    f.label(
        34,
        83,
        "每个条件 24 次。色块记录稳定落座数。右侧汇总各策略在四个条件下的落座和精度。",
        18,
        MUTED,
    )
    for j, robot in enumerate(p.ROBOTS):
        top = 120 + j * 335
        f.rect(24, top, 1152, 320)
        c = (BLUE, GREEN)[j]
        f.label(46, top + 36, ("SCARA", "SO-101")[j], 23, c, bold=True)
        for x, title in zip(
            (247, 332, 417, 502, 643, 768, 900, 1055),
            ("常规", "成像", "换色", "组合", "落座 / 96", "双达标 / 96", "平均距离", "平均角度"),
        ):
            f.label(x, top + 36, title, 16, MUTED, "mm", True)
        for k, name in enumerate(METHODS):
            y = top + 83 + 51 * k
            f.label(46, y, NAMES[k], 18)
            for i, domain in enumerate(DOMAINS):
                ok = int(scores[robot, domain, name]["ok"])
                color = tuple(
                    round(250 + (int(c[a : a + 2], 16) - 250) * (0.05 + 0.95 * ok / 24))
                    for a in (1, 3, 5)
                )
                f.rect(208 + 85 * i, y - 19, 78, 38, color, 5)
                f.label(247 + 85 * i, y, str(ok), 18, "white" if ok >= 15 else INK, "mm", True)
            row = scores[robot, "all", name]
            for x, field in [(643, "ok"), (768, "within")]:
                f.label(x, y, row[field], 19, c, "mm", True)
            f.label(900, y, f"{float(row['mean_xy_mm']):.3f} mm", 18, INK, "mm")
            f.label(1055, y, f"{float(row['mean_yaw_deg']):.3f}°", 18, INK, "mm")
    f.label(
        32,
        807,
        "双达标指松爪时 XY ≤ 1 mm 且偏航误差 ≤ 1°。均值只计实际释放。轮廓拟合在两平台分别拒放 56 次和 2 次。",
        16,
        MUTED,
    )
    f.image.save(OUT / "results.png", optimize=True)


if __name__ == "__main__":
    learning()
    comparison()
