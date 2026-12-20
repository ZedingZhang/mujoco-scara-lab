"""Replay the four measured predictions for one unmodified SO-101 image."""

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import vla_cell as c
from plot_study import font
from vla_physics import prepare, read

FRAME = 152
ACCENTS = ("#ff7b72", "#56d6a0", "#74b5ff", "#ffda67")


def replay():
    rows = [
        r
        for r in read("predictions")
        if int(r["frame"]) == FRAME and r["method"] == "lora" and r["template"] == "0"
    ]
    assert len(rows) == 4
    robot = rows[0]["robot"]
    m = c.model(robot)
    spec = list(c.scenes())[int(rows[0]["scene"])]
    shot = prepare(m, robot, spec)
    traces = []
    for row in rows:
        trace = []
        result = c.execute(
            m,
            robot,
            shot,
            spec,
            int(row["action"]),
            lambda d, trace=trace: trace.append(d.qpos.copy()),
        )
        if result["seated"] != int(row["seated"]):
            raise RuntimeError("Replay mismatch")
        traces.append(trace)
    cam = c.p.mj.MjvCamera()
    cam.lookat[:] = [0.122, -0.015, 0.029]
    cam.distance = 0.314
    cam.azimuth = 90
    cam.elevation = -65
    bg = "#0d2031"
    image = Image.fromarray(np.load(c.OUT / "images.npz")["rgb"][FRAME])
    writer = ffmpeg.write_frames(
        str(c.OUT / "actions.mp4"),
        (1440, 816),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    with c.p.mj.Renderer(m, 304, 484) as view:
        d = shot
        try:
            for t in range(3, len(traces[0]), 8):
                canvas = Image.new("RGB", (1440, 816), bg)
                draw = ImageDraw.Draw(canvas)

                def label(x, y, text, size=10, color="white", draw=draw):
                    draw.text((x, y), text, font=font(size, True), fill=color, anchor="lm")

                label(28, 37, "同一张图，四条指令    /    SmolVLM + LoRA    →    SO-101", 16)
                label(1200, 37, f"仿真时间  {t * 0.005:4.2f} s", 11, "#a9c5db")
                draw.line((28, 76, 1412, 76), fill="#2d4b60", width=3)
                draw.line((28, 76, 28 + 1384 * (t + 1) / len(traces[0]), 76), fill="#6bdfca", width=3)
                label(30, 123, "模型输入   /   RGB", 13)
                canvas.paste(image, (30, 165))
                label(30, 530, "四选一动作词表", 13)
                label(30, 579, "A  左上         B  右上", 11, "#b5d2e8")
                label(30, 619, "C  左下         D  右下", 11, "#b5d2e8")
                label(30, 714, "SO-101  ·  独立测试图 152", 10, "#b5d2e8")
                label(30, 754, "决策后从同一抓取快照分支", 10, "#b5d2e8")
                for j, (row, trace) in enumerate(zip(rows, traces, strict=True)):
                    x, y = 390 + (j % 2) * 520, 109 + (j // 2) * 356
                    label(x, y, row["instruction"], 11, ACCENTS[j])
                    label(x + 428, y, "→ " + c.LETTERS[int(row["action"])], 11)
                    d.qpos[:] = trace[t]
                    c.p.mj.mj_forward(m, d)
                    view.update_scene(d, camera=cam)
                    canvas.paste(Image.fromarray(view.render()), (x, y + 25))
                    if t >= len(trace) - 8:
                        draw.rounded_rectangle((x + 10, y + 275, x + 152, y + 318), radius=6, fill=bg)
                        label(
                            x + 22,
                            y + 296,
                            "正确落座" if int(row["success"]) else "未完成",
                            11,
                            ACCENTS[j],
                        )
                if t >= len(traces[0]) - 8:
                    canvas.save(c.OUT / "actions.png", optimize=True)
                for _ in range(36 if t >= len(traces[0]) - 8 else 1):
                    writer.send(np.asarray(canvas))
        finally:
            writer.close()


if __name__ == "__main__":
    replay()
