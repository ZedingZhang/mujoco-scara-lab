"""Synchronized replay of measured trajectories in the crossing experiment."""

import imageio_ffmpeg as ffmpeg
from PIL import Image, ImageDraw

import reflex as r
import reflex_sim as sim
from plot_study import font


def traces(m):
    import torch

    torch.set_num_threads(1)
    net = r.load()
    runs = []
    with sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as renderer:
        for mode in ("full", "single"):
            samples = []
            a = sim.Transfer(m, renderer, net, "cross", 0, 1, mode)
            if a.grasp() != "carry":
                raise RuntimeError("Unexpected pickup failure")

            def record(d, samples=samples):
                samples.append((d.qpos.copy(), d.mocap_pos.copy()))

            result = a.carry(record=record)
            if result != ("arrived" if mode == "full" else "contact"):
                raise RuntimeError("Replay did not match the measured outcome")
            runs.append(samples)
    return runs


def main():
    m = sim.model()
    runs = traces(m)
    cam = sim.mj.MjvCamera()
    cam.azimuth = 94
    cam.elevation = -64
    cam.distance = 0.34
    cam.lookat[:] = [0, sim.arm.Y, 0.070]
    d = sim.mj.MjData(m)
    writer = ffmpeg.write_frames(
        str(r.OUT / "cross.mp4"),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with sim.mj.Renderer(m, 340, 600) as view:
            for t in range(3, len(runs[0]), 4):
                frame = Image.new("RGB", (1280, 720), "#0d1e2e")
                draw = ImageDraw.Draw(frame)

                def label(x, y, text, size=10, color="#eef6ff", draw=draw):
                    draw.text((x, y), text, font=font(size, True), anchor="lm", fill=color)

                label(30, 38, "横穿避障    /    同一个移动障碍，两种视觉输入", 15)
                label(985, 38, f"0.5× 回放      {(t + 1) * 0.005:.2f}  /  3.20 s", 11)
                for j, samples in enumerate(runs):
                    x = 28 + 624 * j
                    color = ("#55e6c0", "#ffbf70")[j]
                    i = min(t, len(samples) - 1)
                    label(x, 94, ("双帧  ·  读取运动方向", "单帧  ·  仅保留当前位置")[j], 12, color)
                    d.qpos[:], d.mocap_pos[:] = samples[i]
                    sim.mj.mj_forward(m, d)
                    view.update_scene(d, camera=cam)
                    frame.paste(Image.fromarray(view.render()), (x, 124))
                    label(x, 497, "横向位置   /   mm", 9)
                    label(x + 230, 497, "工件", 9, color)
                    label(x + 312, 497, "移动障碍", 9, "#ff73dc")
                    if i == len(samples) - 1:
                        label(x + 438, 497, ("无接触通过", "接触后停止")[j], 10, color)
                    for y in (-60, 0, 60):
                        v = 591 - y
                        draw.line((x + 52, v, x + 590, v), fill="#355069", width=1)
                        label(x + 1, v, str(y), 8, "#a3b6ca")
                    for source in ("post", "part"):
                        line = []
                        for k, (q, pos) in enumerate(samples[: i + 1]):
                            if source == "post" and pos[4, 2] < 0:
                                continue
                            y = (q[7] if source == "part" else pos[4, 1]) - sim.arm.Y
                            line.append((x + 52 + k * 538 / 640, 591 - y * 1000))
                        if len(line) > 1:
                            col = color if source == "part" else "#ff73dc"
                            draw.line(line, fill=col, width=4)
                            u, v = line[-1]
                            draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=col)
                    for k in range(5):
                        label(x + 46 + 132 * k, 688, f"{k * 0.8:.1f} s", 8, "#a3b6ca")
                if t == 379:
                    frame.save(r.OUT / "example.png")
                for _ in range(25 if t == 639 else 1):
                    writer.send(frame.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    main()
