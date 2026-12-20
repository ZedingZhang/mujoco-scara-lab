"""Report plots and MuJoCo replay of the joint-topic audit."""

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from plot_study import BLUE, GREEN, INK, MUTED, RED, Figure, font
from so101 import DT, OUT, mj
from transfer import read


def frames(m, states):
    d = mj.MjData(m)
    overview, close = mj.MjvCamera(), mj.MjvCamera()
    overview.lookat[:] = [0.065, 0.07, 0.14]
    overview.azimuth, overview.elevation, overview.distance = 134, -20, 0.62
    close.lookat[:] = [0.121, -0.04, 0.043]
    close.azimuth, close.elevation, close.distance = 91, -14, 0.156
    stream = ffmpeg.write_frames(
        str(OUT / "so101.mp4"),
        (1344, 656),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    stream.send(None)
    sheet = Figure(444)
    sheet.label(32, 35, "SO-101    /    工况 30    ·    下降时夹具右移 7.5 mm", 25, bold=True)
    # 153 ticks to lift, 108 to finish visual servo, 45 to descend.
    picks = [196, 304, 2 * ((len(states) - 111) // 2)]
    try:
        with mj.Renderer(m, 480, 640) as renderer:
            for i in range(0, len(states), 2):
                q, slot = states[i]
                d.qpos[:], d.mocap_pos[:] = q, slot
                mj.mj_forward(m, d)
                canvas = Image.new("RGB", (1344, 656), "#112739")
                draw = ImageDraw.Draw(canvas)
                t = (i + 1) * DT
                draw.text(
                    (24, 36),
                    "SO-101    /    混合视觉 + 分步探测 PPO",
                    font=font(14, True),
                    anchor="lm",
                )
                draw.text((1320, 36), f"MuJoCo     ·     {t:.2f} s", font=font(12, True), anchor="rm")
                draw.line((24, 71, 24 + 1296 * i / len(states), 71), fill="#55E2C9", width=4)
                for j, camera in enumerate((overview, close)):
                    renderer.update_scene(d, camera=camera)
                    shot = Image.fromarray(renderer.render())
                    canvas.paste(shot, (24 + 656 * j, 90))
                    if i in picks and j == int(i != picks[0]):
                        k = picks.index(i)
                        sheet.image.paste(shot.resize((736, 552)), (64 + 768 * k, 132))
                        label = ["搬运至槽口", "下降后，尚未纠偏", "纠偏后，准备松爪"][k]
                        sheet.label(32 + 384 * k, 370, f"{k + 1}   {label}", 19, bold=True)
                        sheet.label(
                            32 + 384 * k,
                            407,
                            f"{t:.2f} s    工件偏差 {(q[6] - slot[0, 0]) * 1000:+.2f} mm",
                            17,
                            MUTED,
                        )
                phase = (
                    "抓取与抬升"
                    if i < 153
                    else "搬运与视觉纠偏"
                    if i < 261
                    else "下降与夹具偏移"
                    if i < 306
                    else "接触探测与横移"
                    if i < len(states) - 110
                    else "释放与撤离"
                )
                draw.text((24, 612), phase, font=font(13, True), fill="#55E2C9", anchor="lm")
                draw.text(
                    (1320, 612),
                    f"工件相对槽中心的 X 偏差（仅评分）   {(q[6] - slot[0, 0]) * 1000:+.2f} mm",
                    font=font(11, False),
                    anchor="rm",
                )
                stream.send(np.asarray(canvas))
    finally:
        stream.close()
    sheet.image.save(OUT / "cell.png", optimize=True)


def charts():
    f = Figure(795)
    f.label(34, 40, "跨平台迁移    /    同一组 42 条夹具运动脚本", 29, bold=True)
    f.label(
        35,
        81,
        "深色条表示松爪时横向偏差 ≤ 1 mm 的次数，浅色条表示最终稳定落座次数。两项独立计数。",
        18,
        MUTED,
    )
    f.rect(24, 114, 1152, 576)
    for x, title in zip(
        [50, 343, 813, 950, 1104],
        ["平台与策略", "松爪达标   /   落座", "松爪 MAE", "平均周期", "载荷 P95"],
    ):
        f.label(x, 151, title, 17, MUTED, "lm" if x < 800 else "mm", True)
    names = [
        "SCARA   混合视觉",
        "SCARA   残差 PPO",
        "SO-101   混合视觉",
        "SO-101   标记复查",
        "SO-101   定深 PPO",
        "SO-101   分步 PPO",
        "SO-101   双触点 PPO",
    ]
    for i, (name, row) in enumerate(zip(names, read("scores"), strict=True)):
        y = 205 + 71 * i
        color = BLUE if i < 2 else GREEN
        if i == 2:
            f.path([(50, y - 36), (1146, y - 36)], "#DCE6ED")
        f.label(50, y, name, 19, bold=i == 3)
        for key, dy, tint in (("ok", 7, "#ABB9E7" if i < 2 else "#8ACCC3"), ("within", -12, color)):
            f.rect(343, y + dy, 280, 13, "#EFF3F6", 4)
            f.rect(343, y + dy, 280 * int(row[key]) / 42, 13, tint, 4)
        f.label(680, y, f"{row['within']} / {row['ok']}", 18, color, "mm", True)
        f.label(813, y, f"{float(row['mae_mm']):.2f} mm", 18, INK, "mm")
        f.label(950, y, f"{float(row['avg_s']):.2f} s", 18, INK, "mm")
        peak = row["p95_peak_N"]
        f.label(1104, y, f"{float(peak):.1f} N" if peak else "—", 18, RED if peak else MUTED, "mm")
    f.label(
        36,
        723,
        "载荷取每次探测与回撤过程中两指竖向外力绝对值的最大采样值，再按工况取第 95 百分位。",
        17,
        MUTED,
    )
    f.label(
        36, 758, "仅报告 SO-101 接触分支，采样间隔 5 ms。所有结果来自 MuJoCo，未接入真机。", 17, MUTED
    )
    f.image.save(OUT / "transfer.png", optimize=True)

    f = Figure(550)
    f.label(34, 40, "低成本部署前的两项检查", 29, bold=True)
    f.rect(24, 89, 550, 418)
    f.rect(595, 89, 581, 418)
    f.label(48, 129, "复查图像右移后，松爪误差增大", 22, bold=True)
    f.label(48, 171, "每组 42 次，横条长度为松爪 MAE", 17, MUTED)
    for i, (mode, label) in enumerate(
        zip(("control", "shift8", "shift20", "blocked"), ("原图", "+8 px", "+20 px", "遮挡"))
    ):
        g = [r for r in read("camera") if r["mode"] == mode]
        y = 228 + 59 * i
        f.label(48, y, label, 18)
        err = [abs(float(r["release_error_mm"])) for r in g if r["release_error_mm"]]
        if err:
            f.rect(153, y - 11, np.mean(err) * 53, 22, BLUE, 5)
            f.label(544, y, f"{np.mean(err):.2f} mm", 18, BLUE, "rm", True)
        else:
            f.label(153, y, f"{sum(r['outcome'] == 'reject' for r in g)} 次拒放", 18, RED)
    f.label(48, 466, "前三组最终均落座，导轨能容纳部分偏差。", 17, MUTED)
    f.label(621, 129, "夹爪指令和工件宽度共同影响搬运", 22, bold=True)
    f.label(621, 171, "列为闭合指令偏移（刻度），正值表示更松", 17, MUTED)
    for j in range(5):
        f.label(764 + 84 * j, 220, f"{j - 2:+d}" if j != 2 else "0", 17, MUTED, "mm")
        f.label(621, 258 + 40 * j, f"{29.8 + j * 0.1:.1f} mm", 17)
    for r in read("jaw"):
        j = int(r["offset_ticks"]) + 2
        i = round((float(r["width_mm"]) - 29.8) * 10)
        x, y = 764 + j * 84, 258 + i * 40
        ok = int(r["carried"])
        f.rect(x - 38, y - 17, 76, 34, GREEN if ok else RED, 4)
        f.label(x, y, "到位" if ok else "失败", 15, "white", "mm", True)
    f.label(621, 466, "每格一次。到位只检查搬运终点，不含装配。", 17, MUTED)
    f.image.save(OUT / "calibration.png", optimize=True)


if __name__ == "__main__":
    charts()
