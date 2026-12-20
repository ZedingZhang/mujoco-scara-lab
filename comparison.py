"""Replay two recorded physics trajectories through MuJoCo, with a separate telemetry panel."""
import imageio_ffmpeg as ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def record(m, flare, offset, output, trial):
    def font(size, bold=False):
        w = 'Bold' if bold else 'Regular'
        return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{w}.ttc",size,index=2)
    title, small, panel, note = font(27,True), font(18), font(22,True), font(20)
    with mj.Renderer(m, 480, 640) as render:
        series = []
        for mode in ("fixed", "rgb"):
            frames = []
            def capture(model, d, t):
                frames.append((t, d.qpos.copy()))
            result = trial(m, offset, mode, render, capture)
            print(result)
            series.append((frames, result))
        stream = ffmpeg.write_frames(str(output), (1344, 720), fps=25, codec="libx264",
                                     quality=8, output_params=["-movflags", "+faststart"])
        stream.send(None)
        d = mj.MjData(m)
        d.mocap_pos[0,0] += offset / 1000
        try:
            for i in range(len(series[0][0])):
                t = series[0][0][i][0]
                phase = next(label for end,label in [
                    (215, "靠近工件"), (315, "闭爪"), (480,"抬升"), (800,"水平搬运"),
                    (950,"对准槽口"), (1010,"释放"), (1120,"撤离"), (1221,"检查落座")] if t<=end)
                panel_img = Image.new("RGB", (1344,720), "#102233")
                ui = ImageDraw.Draw(panel_img)
                ui.text((24,12),"SCARA   /   机械臂上料对照实验",font=title,fill="#f5fafb")
                ui.text((1320,19),f"MuJoCo   ·   夹具偏移 {offset:+} mm   ·   单侧外扩 {flare} mm   ·   {t/200:.2f} s",
                        font=small,anchor="ra",fill="#bed1e0")
                ui.line((24,64,1320,64),fill="#375264",width=2)
                ui.line((24,64,24+round(1296*t/1216),64),fill="#46d7bd",width=3)
                rgb = np.asarray(panel_img).copy()
                for col,(seq,result) in enumerate(series):
                    left = 24+656*col
                    ui.text((left,78),("A    固定目标坐标","B    俯视相机定位")[col],font=panel,
                            fill=("#f2bd85","#52decb")[col])
                    ui.text((left+640,80),phase,font=small,fill="#d6e3ef", anchor="ra")
                    d.qpos[:] = seq[i][1]
                    mj.mj_forward(m,d)
                    render.update_scene(d, camera="cell" if t < 800 else "inspect")
                    rgb[124:604,left:left+640] = render.render()
                    label = f"目标横向误差  {result['aim_error_mm']:+.2f} mm"
                    ui.text((left,620),label,font=note,fill="#e2e9ed")
                    if t >= 1120:
                        ok = result['outcome']=="ok"
                        ui.text((left+640,617), "稳定落座" if ok else "任务失败",
                                font=panel,anchor="ra", fill="#54e0c5" if ok else "#ffad78")
                ui.text((24,670),"仿真对照    /    同一取件位置与运动轨迹规划方法。相机只在动作前读取一次绿色标记。",font=small,fill="#a7c0d2")
                rgb[:124]=np.asarray(panel_img)[:124]
                rgb[604:]=np.asarray(panel_img)[604:]
                for _ in range(3 if 928<=t<=1016 else 1):
                    stream.send(rgb)
            for _ in range(40):
                stream.send(rgb)
        finally:
            stream.close()
