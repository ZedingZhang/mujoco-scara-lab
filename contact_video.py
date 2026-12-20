"""Slow-motion MuJoCo replay of matched branches of the high-friction test."""
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from contact import OUT, load_actor
from hybrid import frozen, policies
from plot_study import font
from residual_eval import branch, cases
from vision import mj, model


def video():
    task = next(s for s in cases() if s[0][:2] == (18, "friction"))
    m = model()
    d = mj.MjData(m)
    frames = {"hybrid": [], "ppo": []}

    def record(method, state):
        if method in frames:
            frames[method].append((state.time, state.qpos.copy(), state.mocap_pos.copy()))

    with mj.Renderer(m, 480, 640) as renderer:
        rows, steps = branch(m, renderer, task, policies(["aug"])["aug"], frozen(),
                             load_actor(), record)
        result = {r["method"]: r for r in rows}
        moves = [r for r in steps if r["method"]=="ppo"]
        camera = mj.MjvCamera()
        camera.lookat[:] = [frames["ppo"][0][2][0, 0], -.04, .018]
        camera.azimuth, camera.elevation, camera.distance = 90, -16, .16
        stream = ffmpeg.write_frames(str(OUT/"touch.mp4"), (1344,720), fps=25,
                                     codec="libx264", quality=8, output_params=["-movflags","+faststart"])
        stream.send(None)
        try:
            for tick in range(0, len(frames["ppo"]), 2):
                canvas = Image.new("RGB", (1344,720), "#0C2234")
                ui = ImageDraw.Draw(canvas)
                def label(x, y, title, size=11, color="white", anchor="lm"):
                    ui.text((x,y), title, fill=color, font=font(size,True), anchor=anchor)

                label(24,38,"工况 18    /    夹具在下降时向右移动 8.37 mm",14)
                label(1320,38,f"¼ 倍速    ·    分支后 {tick*.005:.2f} s",11,"#BCD4E3","rm")
                ui.line((24,72,1320,72),fill="#36546B",width=3)
                ui.line((24,72,24+1296*tick/(len(frames["ppo"])-1),72),fill="#55E2C9",width=3)
                for j, key in enumerate(frames):
                    x = 24+j*656
                    color = ("#F9BA83","#55E2C9")[j]
                    label(x,103,("A    混合视觉控制","B    混合视觉＋残差 PPO")[j],12,color)
                    t, q, pos = frames[key][min(tick,len(frames[key])-1)]
                    d.time, d.qpos[:], d.mocap_pos[:] = t, q, pos
                    mj.mj_forward(m,d)
                    renderer.update_scene(d,camera=camera)
                    canvas.paste(Image.fromarray(renderer.render()), (x,128))
                    r = result[key]
                    if tick >= len(frames[key])-1:
                        text = "落座" if r["outcome"]=="ok" else "未落座，定格"
                    elif tick >= len(frames[key])-271:
                        text = f"松爪偏差  {r['release_error_mm']:+.3f} mm"
                    else:
                        i, k = divmod(tick,114)
                        stage = "下探" if k < 30 else "抬起" if k < 62 else "横移"
                        text = f"第 {i+1} 次{stage}"
                        if k >= 30:
                            text += f"    ΔX {moves[i]['dx_mm']:+.0f} mm"
                    label(x,642,text,11,color)
                    label(x+640,642,f"工件偏差 {(q[6]-pos[0,0])*1000:+.2f} mm",10,"#E9EFF4","rm")
                label(24,690,"两种策略从同一状态开始。工件偏差用于评分，残差策略仅使用夹指载荷、腕部高度和动作历史。",10,"#B9CFDE")
                for _ in range(30 if tick==len(frames["ppo"])-1 else 1):
                    stream.send(np.asarray(canvas))
        finally:
            stream.close()


if __name__ == "__main__":
    video()
