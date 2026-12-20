"""Rebuild week-three plots and the paired MuJoCo replay."""
import argparse
import csv
from collections import Counter

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from vision import OUT, POLICIES, mj, model, rollout, scenarios
from plot_study import Figure, INK, MUTED, GREEN, BLUE, RED, font

NAMES = ("固定坐标", "仅初始定位", "刷新绝对坐标", "单次相对纠偏", "双次相对纠偏", "双次纠偏＋松爪复核")
COLORS = {"ok": GREEN, "unseated": "#C85234", "reject": "#859AAF"}
CASES = list(scenarios())


def results():
    with (OUT / "runs.csv").open() as f:
        return list(csv.DictReader(f))


def scoreboard():
    data = results()
    grid = [r for r in data if r["suite"] == "grid"]
    fig = Figure(998)
    fig.label(36, 43, "从初始定位到松爪复核", 33, bold=True)
    fig.label(36, 88, "每种策略同测 180 组。拒绝释放计入总尝试，释放后未稳定落座计为误放。", 20, MUTED)
    fig.rect(28, 124, 1144, 393)
    fig.label(54, 162, "主测试  /  每行 180 次", 20, bold=True)
    for x, (key, title) in zip((345, 476, 607), zip(COLORS, ("落座", "误放", "拒放"))):
        fig.rect(x, 153, 18, 18, COLORS[key], 3)
        fig.label(x+28, 161, title, 18)
    for j, title in enumerate(("落座", "误放", "拒放", "落座率")):
        fig.label(860+j*80, 161, title, 18, MUTED, "mm", True)
    for i, (p, name) in enumerate(zip(POLICIES, NAMES)):
        y = 218 + 51*i
        totals = Counter(r["outcome"] for r in grid if r["policy"] == p)
        assert sum(totals[k] for k in COLORS) == 180
        fig.label(53, y, name, 20, INK, bold=i == 5)
        x = 268
        for j, (k, color) in enumerate(COLORS.items()):
            n = totals[k]
            if n:
                fig.rect(x, y-13, 3*n, 26, color, 0)
                x += 3*n
            fig.label(860+j*80, y, str(n), 20, INK, "mm")
        fig.label(1100, y, f"{totals['ok']/180:.1%}", 21, GREEN, "mm", True)

    fig.label(36, 560, "下降期间夹具再移动 8 mm，会怎样？", 24, bold=True)
    for j, policy in enumerate(("servo", "guarded")):
        x = 28+580*j
        group = [r for r in data if r["suite"] == "stress" and float(r["after"]) != 0
                 and r["policy"] == policy]
        ok = sum(r["outcome"] == "ok" for r in group)
        fig.rect(x, 599, 564, 166)
        fig.label(x+25, 637, NAMES[j+4], 22, INK, bold=True)
        fig.label(x+25, 708, f"{ok} / {len(group)}", 40, GREEN if j else RED, bold=True)
        fig.label(x+538, 708, f"仿真周期  {float(group[0]['sim_s']):.2f} s", 22, MUTED, "rm")
    fig.label(600, 802, "下方为单独的压力测试。复核发现位移后，机械臂保持闭爪，抬升并重新对准一次。", 18, MUTED, "mm")
    fig.rect(28, 842, 1144, 125)
    fig.label(55, 876, "冻结策略后，再测 48 组新工况", 20, INK, bold=True)
    fig.label(1140, 876, "下降时位移幅度 1.5–12 mm，叠加标定误差与不同遮挡", 18, MUTED, "rm")
    for j, p in enumerate(("servo", "guarded")):
        g = Counter(r["outcome"] for r in data if r["suite"] == "holdout" and r["policy"] == p)
        text = f"{NAMES[j+4]}    {g['ok']} 落座   /   {g['unseated']} 误放   /   {g['reject']} 拒放"
        fig.label(55+540*j, 926, text, 21, GREEN if j else INK, bold=True)
    fig.image.save(OUT/"performance.png", optimize=True)


def sequence():
    """Use actual RGB observations and controller logs, not ground truth."""
    m = model()
    frames = {}
    with mj.Renderer(m, 480, 640) as sensor:
        result, log = rollout(m, sensor, CASES[85][1], "guarded",
                              observe=lambda tick, img: frames.update({tick: img.copy()}))
    fig = Figure(612)
    fig.label(30, 43, "相机看到的二次纠偏", 32, bold=True)
    fig.label(30, 86, "工况 85   /   夹具向右移动 8 mm，标定偏差 −6 mm，标记部分遮挡。三帧均来自控制器使用的 RGB 图像。", 18, MUTED)
    for j, (tick, row) in enumerate(zip((800, 910, 1020), log[1:4])):
        x = 24 + j*386
        fig.rect(x, 125, 380, 407)
        fig.label(x+17, 156, f"{row['time_s']:.2f} s", 21, MUTED, bold=True)
        fig.label(x+362, 156, ("第一次修正", "第二次修正", "允许下降")[j],
                  20, GREEN if j==2 else BLUE, "rm", True)
        # Source frame shown at native resolution on the 2x canvas.
        fig.image.paste(Image.fromarray(frames[tick]), ((x+30)*2, 188*2))
        residual = row["marker_mm"]-row["part_mm"]
        fig.label(x+190, 461, f"相对偏差   {residual:+.2f} mm", 21, INK, "mm", True)
        dx = row["target_mm"]-log[j]["target_mm"]
        fig.label(x+190, 500, f"横向修正   {dx:+.2f} mm", 18, MUTED, "mm")
    fig.label(600, 571, f"单次最多移动 10 mm。松爪前横向误差 {result['release_error_mm']:+.3f} mm，工件稳定落座。",
              20, INK, "mm")
    fig.image.save(OUT/"feedback.png", optimize=True)


def video():
    """Same scripted motion for both trials. Freeze the shorter trial at its final state."""
    m = model()
    case = CASES[181][1]
    series = []
    d = mj.MjData(m)
    with mj.Renderer(m, 480, 640) as sensor:
        for p in ("servo", "guarded"):
            frames = []
            result, _ = rollout(m, sensor, case, p, record=lambda *frame: frames.append(frame))
            series.append((frames, result))
        stream = ffmpeg.write_frames(str(OUT/"recovery.mp4"), (1344, 720), fps=25,
                                     codec="libx264", quality=8, output_params=["-movflags", "+faststart"])
        stream.send(None)
        try:
            for i, (time, _, _) in enumerate(series[1][0]):
                canvas = Image.new("RGB", (1344, 720), "#0C2234")
                ui = ImageDraw.Draw(canvas)
                ui.text((24, 18), "SCARA    /    下降途中夹具再次移动", font=font(14, True), fill="white")
                ui.text((1320, 21), f"工况 181    ·    额外位移 −8 mm    ·    {time:.2f} s",
                        font=font(11, False), anchor="ra", fill="#BBD1DF")
                ui.line((24, 70, 24+round(1296*time/9.25), 70), fill="#46D7BD", width=3)
                for col, (frames, result) in enumerate(series):
                    t, q, slot = frames[min(i, len(frames)-1)]
                    x = 24+656*col
                    color = ("#F9BA83", "#55E2C9")[col]
                    ui.text((x, 82), ("A    双次纠偏", "B    双次纠偏 + 松爪前复核")[col],
                            font=font(12, True), fill=color)
                    d.qpos[:], d.mocap_pos[:] = q, slot
                    mj.mj_forward(m, d)
                    sensor.update_scene(d, camera="cell" if t < 3.72 else "inspect")
                    canvas.paste(Image.fromarray(sensor.render()), (x, 122))
                    retry = [(6.6, "复核发现偏差，闭爪抬升"), (7.15, "重新定位并横移"),
                             (7.9, "再次下降并复核")] if result["recovery"] else []
                    phase = next(name for end, name in [
                        (2.4, "抓取与抬升"), (4., "搬运"), (5.1, "两次视觉纠偏"),
                        (5.45, "下降中，夹具向左移动"), (5.85, "到达放料高度"),
                        *retry,
                        (result["sim_s"]-.05, "已释放，等待判定"),
                        (10., "稳定落座" if result["outcome"] == "ok" else "未落座，画面定格")
                    ] if t <= end)
                    ui.text((x, 620), phase, font=font(11, True), fill=color)
                    ui.text((x+640, 621), f"工件相对槽心  {(q[6]-slot[0,0])*1000:+.2f} mm",
                            font=font(10, False), fill="#E9EFF4", anchor="ra")
                ui.text((24, 671), "同一场景的两次物理仿真。横向误差来自评测记录，控制器只读取相机图像。",
                        font=font(10, False), fill="#ADC6D8")
                for _ in range(35 if i == len(series[1][0])-1 else 1):
                    stream.send(np.asarray(canvas))
        finally:
            stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    scoreboard()
    sequence()
    if args.video:
        video()
