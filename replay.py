"""Synchronous MuJoCo viewer. Render a recorded rollout without a second physics thread."""
from time import perf_counter

import glfw
import mujoco as mj


def play(model, offset, frames, once, decorate=None):
    if not glfw.init():
        raise RuntimeError("A desktop display is required. Use --video for headless rendering.")
    context = None
    window = None
    try:
        glfw.window_hint(glfw.SAMPLES, 4)
        window = glfw.create_window(1000, 720, "SCARA   |   Space: pause   R: restart   C: camera   Esc: close", None, None)
        if not window:
            raise RuntimeError("Could not open the 3D window")
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        data = mj.MjData(model)
        data.mocap_pos[0, 0] += offset/1000
        scene = mj.MjvScene(model, maxgeom=500)
        options = mj.MjvOption()
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        cam = mj.MjvCamera()
        cam.lookat[:] = [0, .04, .155]
        cam.distance, cam.azimuth, cam.elevation = .72, 106, -28
        cameras = [None, "inspect", "top"]
        index, elapsed, paused = 0, 0., False
        pointer = glfw.get_cursor_pos(window)

        def key(win, code, scancode, action, mods):
            nonlocal elapsed, paused, index
            if action != glfw.PRESS:
                return
            if code == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif code == glfw.KEY_SPACE:
                paused = not paused
            elif code == glfw.KEY_R:
                elapsed = 0.
            elif code == glfw.KEY_C:
                index = (index+1) % len(cameras)
                if index:
                    cam.type = mj.mjtCamera.mjCAMERA_FIXED
                    cam.fixedcamid = model.cam(cameras[index]).id
                else:
                    cam.type = mj.mjtCamera.mjCAMERA_FREE

        def rotate(win, x, y):
            nonlocal pointer
            dx, dy = x-pointer[0], y-pointer[1]
            pointer = x, y
            if not index and glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
                cam.azimuth -= dx*.3
                cam.elevation = min(0., max(-89., cam.elevation-dy*.3))

        def zoom(win, dx, dy):
            cam.distance = min(2., max(.18, cam.distance*.9**dy))

        glfw.set_key_callback(window, key)
        glfw.set_cursor_pos_callback(window, rotate)
        glfw.set_scroll_callback(window, zoom)
        last = perf_counter()
        while not glfw.window_should_close(window):
            now = perf_counter()
            if not paused:
                elapsed += now-last
            last = now
            if elapsed > frames[-1][0]+.45:
                if once:
                    break
                elapsed = 0.
            frame = frames[min(int(elapsed/.04), len(frames)-1)]
            data.time, data.qpos[:] = frame[:2]
            if len(frame) == 3:
                data.mocap_pos[:] = frame[2]
            mj.mj_forward(model, data)
            mj.mjv_updateScene(model, data, options, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
            if decorate:
                decorate(scene, data.time)
            width, height = glfw.get_framebuffer_size(window)
            mj.mjr_render(mj.MjrRect(0,0,width,height), scene, context)
            glfw.swap_buffers(window)
            glfw.wait_events_timeout(.008)
    finally:
        if context:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
