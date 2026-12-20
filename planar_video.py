"""Replay a measured SO-101 placement with three control policies."""

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from planar import OUT, cases, mj, model, pickup, read, run
from plot_study import GREEN, MUTED, RED, Figure, font

INDEX = 6
NAMES = {"xy": "只纠正 XY", "pose": "XY + 偏航角", "servo": "XY + 偏航角 + 低位复查"}


def replay():
    m = model("so101")
    d = pickup(m, "so101")
    spec = next(s for s in cases(INDEX) if s[0] == "combined")
    frames = {name: [] for name in NAMES}

    def record(method, state):
        frames[method].append((state.qpos.copy(), state.mocap_pos.copy(), state.mocap_quat.copy()))

    with mj.Renderer(m, 480, 640) as rgb:
        results = {
            r["method"]: r for r in run(m, "so101", d, rgb, INDEX, spec, record=record, methods=NAMES)
        }
    for row in read("runs"):
        if (
            row["case"] == str(INDEX)
            and row["domain"] == "combined"
            and row["robot"] == "so101"
            and row["method"] in NAMES
        ):
            r = results[row["method"]]
            if row["outcome"] != r["outcome"] or any(
                abs(float(row[k]) - r[k]) > 1e-5 for k in ("xy_mm", "yaw_deg")
            ):
                raise RuntimeError("Replay differs from measured run")
    comparison(
        m,
        d,
        frames,
        results,
        NAMES,
        OUT,
        "SO-101    /    同一抓取状态下，三种策略如何松爪？",
        "组合扰动 · 工况 6    /    夹具在下降中又移动了 (−5.98, −2.97) mm，偏航角再变 −3.18°",
        "SO-101    /    组合扰动 · 工况 6    /    下降时夹具继续平移和旋转",
    )


def comparison(m, d, frames, results, names, out, title_text, subtitle, headline):
    """Side-by-side physical replay of three or four approaches, from hover to settlement."""
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.112, -0.040, 0.040]
    camera.azimuth, camera.elevation, camera.distance = 90, -54, 0.147
    count = len(names)
    if count not in (3, 4):
        raise ValueError("Expected three or four columns")
    width = 16 + 496 * count
    pitch = 386 if count == 3 else 290
    img_w, img_h = (744, 570) if count == 3 else (552, 424)
    row_h = img_h // 2 + 38
    sheet = Figure(144 + 2 * row_h)
    sheet.label(28, 34, title_text, 25, bold=True)
    sheet.label(28, 74, subtitle, 17, MUTED)
    writer = ffmpeg.write_frames(
        str(out / "pose.mp4"),
        (width, 608),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    duration = max(map(len, frames.values()))
    with mj.Renderer(m, 368, 480) as view:

        def render(name, t):
            q, slot, quat = frames[name][t]
            d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = q, slot, quat
            mj.mj_forward(m, d)
            view.update_scene(d, camera=camera)
            return Image.fromarray(view.render())

        try:
            for j, (name, title) in enumerate(names.items()):
                x = 28 + pitch * j
                r = results[name]
                color = GREEN if r["outcome"] == "ok" else RED
                if "checks" in r:
                    title += f"  ·  {r['checks']} 次"
                sheet.label(x, 119, title, 20, bold=True)
                for k, t in enumerate((-497, -1)):
                    img = render(name, t)
                    sheet.image.paste(
                        img.resize((img_w, img_h), Image.Resampling.LANCZOS), (x * 2, 280 + 2 * row_h * k)
                    )
                sheet.label(
                    x, 120 + row_h, f"松爪偏差   {r['xy_mm']:.2f} mm    /    {r['yaw_deg']:.2f}°", 17, MUTED
                )
                status = "稳定落座" if r["outcome"] == "ok" else "未落座"
                if "checks" in r:
                    passed = r["xy_mm"] <= 1 and r["yaw_deg"] <= 1
                    status += "   /   双达标" if passed else "   /   松爪超差"
                    if not passed:
                        color = RED
                sheet.label(x, 120 + 2 * row_h, status, 18, color, bold=True)
            sheet.image.save(out / "placement.png", optimize=True)
            for t in range(3, duration, 4):
                canvas = Image.new("RGB", (width, 608), "#10263A")
                draw = ImageDraw.Draw(canvas)

                def label(x, y, text, size=12, color="white", anchor="lm", draw=draw):
                    draw.text((x, y), text, font=font(size, True), fill=color, anchor=anchor)

                label(20, 35, headline, 14)
                label(width - 20, 35, f"悬停后 {(t + 1) * 0.005:.2f} s     ·     0.5×", 12, "#A4CDDD", "rm")
                draw.line((20, 68, 20 + (width - 40) * (t + 1) / duration, 68), fill="#59DEBD", width=4)
                for j, (name, title) in enumerate(names.items()):
                    x = 16 + 496 * j
                    r = results[name]
                    if "checks" in r:
                        title += f"   /   {r['checks']} 次复查，{r['frames']} 帧"
                    label(x, 98, title)
                    size = len(frames[name])
                    canvas.paste(render(name, min(t, size - 1)), (x, 124))
                    if t >= size - 1:
                        phase = "稳定落座" if r["outcome"] == "ok" else "未落座"
                    elif t < 160:
                        phase = "悬停纠偏"
                    elif t < 360:
                        phase = "下降"
                    elif t < size - 496:
                        phase = "低位复查与调整" if "checks" in r else "复查后抬升、纠偏、再下降"
                    else:
                        phase = "松爪与撤离"
                    label(x, 525, phase, 11, "#FFAF87" if phase == "未落座" else "#59DEBD")
                    if t >= size - 496:
                        label(
                            x,
                            568,
                            f"松爪误差    {r['xy_mm']:.2f} mm    /    {r['yaw_deg']:.2f}°",
                            11,
                            "#C9DAE4",
                        )
                for _ in range(30 if t == duration - 1 else 1):
                    writer.send(np.asarray(canvas))
        finally:
            writer.close()


if __name__ == "__main__":
    replay()
