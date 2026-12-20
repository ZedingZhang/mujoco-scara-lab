"""Side-by-side replay from one real simulation snapshot. The last column adds a waypoint offset."""

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from continuous_data import HIGH, LOW, OUT, cell, disturbance, p, read, scene, specs
from continuous_encoder import online
from continuous_sim import pose, prepare, run, unpack
from plot_study import GREEN, MUTED, RED, Figure, font

FRAME, SLOT = 459, 3
NAMES = {
    "discrete": "固定坐标",
    "direct": "直接回归",
    "hard": "选槽＋局部回归",
    "hard_encoder": "加入偏移＋编码器反馈",
}


def replay():
    rows = {
        r["method"]: r for r in read("actions") if (int(r["frame"]), int(r["slot"])) == (FRAME, SLOT)
    }
    spec = list(specs())[int(rows["hard"]["scene"])]
    robot = rows["hard"]["robot"]
    m = cell.model(robot)
    d = prepare(m, robot, spec)
    goal = scene(spec)[1][SLOT]
    traces, results = {}, {}
    for method in NAMES:
        trace = []
        if method == "hard_encoder":
            r = rows["hard"]
            first = np.clip(pose(r, "step0") + disturbance(r["scene"]), LOW, HIGH)
            actions = online(m, robot, pose(r, "pred"), first, [])
        else:
            actions = unpack(rows[method])
        result = run(
            m, robot, d, spec, goal, actions, lambda x, trace=trace: trace.append(x.qpos.copy())
        )
        traces[method] = trace
        results[method] = result
        print(method, result)
        ref = next(
            r
            for r in read("hard_encoder" if method == "hard_encoder" else "runs")
            if int(r["frame"]) == FRAME and int(r["slot"]) == SLOT and r["method"] == method
        )
        if result["outcome"] != ref["outcome"] or any(
            abs(result[k] - float(ref[k])) > 0.02 for k in ("xy_mm", "yaw_deg")
        ):
            raise RuntimeError("Replay mismatch")
    cam = p.mj.MjvCamera()
    cam.lookat[:] = [p.DROP + goal[0] * 0.001, p.arm.Y + goal[1] * 0.001, 0.018]
    cam.azimuth, cam.elevation, cam.distance = 90, -59, 0.15
    sheet = Figure(710)
    title = f"SO-101    /    {rows['hard']['instruction']}"
    sheet.label(28, 36, title, 28, bold=True)
    sheet.label(
        28,
        82,
        "同一抓取快照  ·  上排为松爪前，下排为仿真结束时。最右列额外施加航点偏移后，读取关节编码器纠偏。",
        17,
        MUTED,
    )
    writer = ffmpeg.write_frames(
        str(OUT / "continuous.mp4"),
        (1600, 560),
        fps=25,
        codec="libx264",
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    size = max(map(len, traces.values()))
    with p.mj.Renderer(m, 304, 384) as view:

        def render(method, t):
            d.qpos[:] = traces[method][t]
            p.mj.mj_forward(m, d)
            view.update_scene(d, camera=cam)
            return Image.fromarray(view.render())

        try:
            for j, (method, name) in enumerate(NAMES.items()):
                x = 28 + 290 * j
                r = results[method]
                sheet.label(x, 129, name, 19, bold=True)
                for k, t in enumerate((-497, -1)):
                    im = render(method, t)
                    sheet.image.paste(
                        im.resize((550, 436), Image.Resampling.LANCZOS), (x * 2, 304 + k * 524)
                    )
                sheet.label(
                    x, 392, f"松爪   {r['xy_mm']:.2f} mm   /   {r['yaw_deg']:.2f}°", 17, MUTED
                )
                status = ("落座" if r["outcome"] == "ok" else "未落座") + (
                    "  ·  双达标" if r["within"] else "  ·  松爪超差"
                )
                sheet.label(x, 667, status, 18, GREEN if r["within"] else RED, bold=True)
            sheet.image.save(OUT / "example.png", optimize=True)
            for t in range(3, size, 8):
                canvas = Image.new("RGB", (1600, 560), "#10263A")
                draw = ImageDraw.Draw(canvas)

                def label(x, y, text, sz=11, color="white", draw=draw):
                    draw.text((x, y), text, font=font(sz, True), fill=color, anchor="lm")

                label(20, 34, title, 15)
                label(1150, 34, f"从悬停开始    {(t + 1) * 0.005:.2f} s    /    1×", 12, "#A4CDDD")
                draw.line((20, 67, 20 + 1560 * (t + 1) / size, 67), fill="#59DEBD", width=4)
                for j, (method, name) in enumerate(NAMES.items()):
                    x = 8 + 398 * j
                    label(x + 5, 100, name, 12)
                    n = len(traces[method])
                    canvas.paste(render(method, min(t, n - 1)), (x, 124))
                    r = results[method]
                    if t >= n - 496:
                        label(
                            x + 6, 473, f"松爪误差   {r['xy_mm']:.2f} mm    /    {r['yaw_deg']:.2f}°"
                        )
                    phase = (
                        "移动至槽口"
                        if t < 356
                        else "下降"
                        if t < 556
                        else "复查与纠偏"
                        if t < n - 496
                        else "松爪与撤离"
                        if t < n - 1
                        else ("稳定落座" if r["outcome"] == "ok" else "未落座")
                    )
                    label(x + 6, 522, phase, 12, "#59DEBD" if phase != "未落座" else "#FFA679")
                for _ in range(35 if t >= size - 8 else 1):
                    writer.send(np.asarray(canvas))
        finally:
            writer.close()


if __name__ == "__main__":
    replay()
