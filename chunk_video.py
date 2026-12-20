"""Replay one SO-101 held-out request with synchronized path panels and physics checks."""

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import chunk_data as c
import chunk_sim
from continuous_data import cell, p
from plot_study import font

FRAME, SLOT = 473, 1
NAMES = {"mlp": "MLP", "act": "ACT", "flow": "Flow Matching"}
COLORS = ["#65C6FF", "#F9BD62", "#56E1B8"]


def main():
    rows = [
        r
        for r in c.read("runs")
        if int(r["frame"]) == FRAME and int(r["slot"]) == SLOT and r["method"] in NAMES
    ]
    assert [r["method"] for r in rows] == list(NAMES)
    robot = rows[0]["robot"]
    spec = list(c.data.specs())[int(rows[0]["scene"])]
    goal = c.data.scene(spec)[1][SLOT]
    m = cell.model(robot)
    d = chunk_sim.sim.prepare(m, robot, spec)
    plans = np.load(c.OUT / "plans.npz")["path"]
    traces = []
    for row in rows:
        trace = []
        result, _ = chunk_sim.execute(
            m,
            robot,
            d,
            spec,
            goal,
            plans[int(row["id"])],
            lambda s, trace=trace: trace.append(s.qpos.copy()),
        )
        assert result["outcome"] == row["outcome"] and abs(result["jerk"] - float(row["jerk"])) < 0.01
        traces.append(trace)
    cam = p.mj.MjvCamera()
    cam.azimuth = 90
    cam.elevation = -67
    cam.distance = 0.213
    cam.lookat[:] = [p.DROP + goal[0] * 0.00065, p.arm.Y + goal[1] * 0.00065, 0.041]
    writer = ffmpeg.write_frames(
        str(c.OUT / "chunks.mp4"),
        (1440, 720),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    size = len(traces[0])
    with p.mj.Renderer(m, 368, 452) as view:
        try:
            for t in range(3, size, 8):
                frame = Image.new("RGB", (1440, 720), "#10263A")
                draw = ImageDraw.Draw(frame)

                def label(x, y, s, sz=12, color="white", draw=draw):
                    draw.text((x, y), s, font=font(sz, True), fill=color, anchor="lm")

                label(20, 36, "SO-101  /  " + rows[0]["instruction"] + "    ·    16 步连续动作", 15)
                label(
                    1110,
                    36,
                    f"悬停后    {(t + 1) * 0.005:.2f}  /  {size * 0.005:.2f} s",
                    12,
                    "#B5D8E9",
                )
                for j, row in enumerate(rows):
                    x = 14 + 476 * j
                    color = COLORS[j]
                    label(x + 5, 91, NAMES[row["method"]], 15, color)
                    d.qpos[:] = traces[j][t]
                    p.mj.mj_forward(m, d)
                    view.update_scene(d, camera=cam)
                    frame.paste(Image.fromarray(view.render()), (x, 122))
                    label(x + 4, 519, "X 相对直线路径的偏移 (mm)", 10, "#B9D2DE")
                    a = plans[int(row["id"])]
                    bend = np.r_[0, a[:, 0] - a[:, 1] * a[-1, 0] / a[-1, 1]]
                    points = [(x + 10 + 27 * k, 590 - 10 * v) for k, v in enumerate(bend)]
                    draw.line([(x + 10, 590), (x + 442, 590)], fill="#5E778B", width=2)
                    draw.line(points, fill="#688395", width=3)
                    end = min(16, (t + 1) // 20)
                    if end:
                        draw.line(points[: end + 1], fill=color, width=4)
                    for a, b in points[: end + 1]:
                        draw.ellipse((a - 4, b - 4, a + 4, b + 4), fill=color)
                    if t < 556:
                        label(x + 5, 673, "移动至目标" if t < 356 else "下降至松爪高度", 12)
                    else:
                        label(
                            x + 5,
                            673,
                            f"松爪   {float(row['xy_mm']):.2f} mm    {float(row['yaw_deg']):.2f}°",
                            12,
                        )
                        if t >= size - 8:
                            label(
                                x + 307,
                                673,
                                "落座" if row["outcome"] == "ok" else "未落座",
                                12,
                                color,
                            )
                if t == 555:
                    frame.save(c.OUT / "example.png", optimize=True)
                for _ in range(40 if t >= size - 8 else 1):
                    writer.send(np.asarray(frame))
        finally:
            writer.close()
    print(ffmpeg.count_frames_and_secs(str(c.OUT / "chunks.mp4")))


if __name__ == "__main__":
    main()
