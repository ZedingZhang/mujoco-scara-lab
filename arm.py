"""Local SCARA loading experiment. Distances in SI except CLI and CSV fields marked mm."""
import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
PICK, DROP, Y = -.115, .115, -.04
OPEN, CLOSED = .026, .015
WALLS = (0, 4, 8)


def cell_xml(flare, knee_mm):
    """Keep the 32 mm throat and 18 mm rail height fixed across designs."""
    if not (0 <= flare < 16 and 0 < knee_mm < 18):
        raise ValueError("Expected 0 <= flare < 16 and 0 < knee_mm < 18")
    section = [(16, 0), (32, 0), (32, 18), (16 + flare, 18)]
    if flare:
        section.append((16, knee_mm))
    assets, geoms = [], []
    for side, name in ((1, "east"), (-1, "west")):
        vertices = " ".join(f"{side*x} {y} {z}" for x, z in section for y in (-40, 40))
        assets.append(f'<mesh name="{name}" scale=".001 .001 .001" vertex="{vertices}"/>')
        geoms.append(f'<geom type="mesh" mesh="{name}" material="blue"/>')
    xml = (ROOT / "scara.xml").read_text()
    xml = xml.replace("<!-- RAIL_ASSETS -->", "".join(assets))
    xml = xml.replace("<!-- RAIL_GEOMS -->", "".join(geoms))
    return xml


def build(flare, dt_ms=1.0, *, knee_mm=8):
    model = mj.MjModel.from_xml_string(cell_xml(flare, knee_mm))
    model.opt.timestep = dt_ms / 1000
    return model


def fixture(flare, knee, rail_mu, table_mu, dt):
    if not all(.2 <= mu <= 1.5 for mu in (rail_mu, table_mu)):
        raise ValueError("Surface friction must be in [0.2, 1.5]")
    m = build(flare, dt, knee_mm=knee)
    # Keep the part below both surfaces. Check actual pair values in the asset audit.
    m.geom("workpiece").friction[0] = .2
    m.geom("table").friction[0] = table_mu
    rails = m.geom_bodyid == m.body("slot").id
    m.geom_friction[rails & (m.geom_type == mj.mjtGeom.mjGEOM_MESH), 0] = rail_mu
    return m


def ik(x, z, gap, *, y=Y, yaw=0.):
    # Both links point down the -Y axis at zero joint angle.
    a, b, y = .20, .17, y - .22
    elbow = math.acos((x*x + y*y - a*a - b*b) / (2*a*b))
    shoulder = math.atan2(x, -y) - math.atan2(b*math.sin(elbow), a + b*math.cos(elbow))
    return [shoulder, elbow, z, yaw-shoulder-elbow, gap, gap]


def trajectory(target, release_z=.028):
    # Time in controller ticks (5 ms). Smooth Cartesian segments, then joint servos.
    waypoints = [
        (0, PICK, .083, OPEN), (50, PICK, .083, OPEN),
        (180, PICK, .0065, OPEN), (215, PICK, .0065, OPEN),
        (275, PICK, .0065, CLOSED), (315, PICK, .0065, CLOSED),
        (445, PICK, .083, CLOSED), (480, PICK, .083, CLOSED),
        (760, target, .083, CLOSED), (800, target, .083, CLOSED),
        (910, target, release_z, CLOSED), (950, target, release_z, CLOSED),
        (980, target, release_z, OPEN), (1010, target, release_z, OPEN),
        (1120, target, .093, OPEN), (1220, target, .093, OPEN),
    ]
    for (t0, *a), (t1, *b) in zip(waypoints, waypoints[1:]):
        for t in range(t0+1, t1+1):
            u = (t-t0) / (t1-t0)
            k = u**3 * (10 - 15*u + 6*u*u)
            yield t, ik(*(p+(q-p)*k for p, q in zip(a, b)))


def camera_x(renderer, d):
    # One overhead RGB image, known intrinsics and marker height. No target pose input.
    renderer.update_scene(d, camera="top")
    rgb = renderer.render().astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    rows, cols = np.where((g > 100) & (g > 2*r) & (g > 2*b))
    if len(cols) < 15:
        raise ValueError("Green reference marker not visible")
    h, w = rgb.shape[:2]
    focal = .5*h / math.tan(math.radians(16))
    return DROP + (cols.mean() - (w-1)*.5) * (.350-.001) / focal


def settled(d, slot_x):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, d.qpos[9:13])
    R = rot.reshape(3, 3)
    rx, ry, _ = np.abs(R) @ np.array([.015, .010, .006])
    x, y, z = d.qpos[6:9]
    return (abs(x-slot_x)+rx <= .0161 and abs(y-Y)+ry <= .0401
            and abs(z-.006) < .0003 and R[2, 2] >= .99939
            and np.linalg.norm(d.qvel[6:9]) < .005 and np.linalg.norm(d.qvel[9:]) < .1)


def trial(m, offset, mode, sensor=None, frame=None, *, bias_mm=3.,
          release_z=.028, on_tick=None):
    """Shift the fixture by offset mm. Only the evaluator reads its actual pose."""
    d = mj.MjData(m)
    slot_x = DROP + offset/1000
    d.mocap_pos[0, 0] = slot_x
    d.qpos[:6] = d.ctrl[:] = ik(PICK, .083, OPEN)
    mj.mj_forward(m, d)
    target = DROP if mode == "fixed" else camera_x(sensor, d)
    if mode == "bias":
        target += bias_mm / 1000  # Simulated X calibration error
    if abs(target-DROP) > .02:
        raise ValueError("Marker estimate outside work area")
    checks = []
    substeps = round(.005 / m.opt.timestep)
    for t, command in trajectory(target, release_z):
        d.ctrl[:] = command
        mj.mj_step(m, d, nstep=substeps)
        if on_tick is not None:
            on_tick(m, d, t, target)
        if t == 480:
            lifted = d.qpos[8] > .060 and abs(d.qpos[6]-PICK) < .004
        if t == 950:
            carried = d.qpos[8] > .022 and abs(d.qpos[6]-target) < .004
            release_error = (d.qpos[6] - slot_x) * 1000
        if t > 1020:
            checks.append(settled(d, slot_x))
        if frame and t % 8 == 0:
            frame(m, d, t)
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise RuntimeError("Unstable simulation")
    outcome = ("miss" if not lifted else "slip" if not carried else
               "unseated" if not all(checks) else "ok")
    return dict(mode=mode, offset_mm=offset, aim_error_mm=round(float(target-slot_x)*1000, 3),
                release_error_mm=round(float(release_error), 3),
                final_z_mm=round(float(d.qpos[8])*1000, 3), outcome=outcome)


def sweep(filename, dt_ms):
    start = perf_counter()
    rows = []
    for flare in WALLS:
        m = build(flare, dt_ms)
        with mj.Renderer(m, 480, 640) as sensor:
            for mode in ("fixed", "rgb", "bias"):
                group = [dict(dt_ms=dt_ms, flare_mm=flare, **trial(m, x, mode, sensor)) for x in range(-10, 11)]
                rows.extend(group)
                count = sum(r["outcome"] == "ok" for r in group)
                print(f"{flare} mm  {mode:5}  {count}/21", flush=True)
    with filename.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} episodes in {perf_counter()-start:.2f}s. Saved {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset", type=float, default=6, help="fixture shift (mm)")
    parser.add_argument("--flare", type=int, choices=range(16), default=4, help="lead-in per side (mm)")
    parser.add_argument("--knee-mm", type=int, choices=range(1, 18), default=8,
                        help="height of straight wall below lead-in")
    parser.add_argument("--rail-mu", type=float, default=.5)
    parser.add_argument("--table-mu", type=float, default=.5)
    parser.add_argument("--mode", choices=["fixed", "rgb", "bias"], default="rgb")
    parser.add_argument("--dt-ms", type=float, choices=(.125,.25,.5,1.), default=1., help="physics step in ms")
    parser.add_argument("--bias-mm", type=float, help="X calibration error for a single bias trial (default +3 mm)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sweep", type=Path, metavar="CSV", help="run all 189 cases")
    group.add_argument("--view", action="store_true", help="loop the experiment in a 3D viewer")
    group.add_argument("--video", type=Path, metavar="MP4", help="export side-by-side comparison")
    parser.add_argument("--once", action="store_true", help="close the viewer after one episode")
    args = parser.parse_args()
    if not -10 <= args.offset <= 10:
        parser.error("--offset requires a value from -10 to 10 mm")
    if args.once and not args.view:
        parser.error("--once requires --view")
    if args.bias_mm is not None and (args.sweep or args.video or args.mode != "bias"
                                     or not math.isfinite(args.bias_mm) or abs(args.bias_mm) > 9):
        parser.error("--bias-mm requires a single --mode bias trial and a finite value from -9 to 9")
    if args.sweep:
        if (args.flare, args.knee_mm, args.rail_mu, args.table_mu) != (4, 8, .5, .5):
            parser.error("--sweep has fixed geometry and friction. Use optimize.py for a design scan.")
        sweep(args.sweep, args.dt_ms)
        return
    if not all(.2 <= mu <= 1.5 for mu in (args.rail_mu, args.table_mu)):
        parser.error("Surface friction must be in [0.2, 1.5]")
    m = fixture(args.flare, args.knee_mm, args.rail_mu, args.table_mu, args.dt_ms)
    if args.video:
        from comparison import record
        record(m, args.flare, args.offset, args.video, trial)
        return
    frames = []

    def capture(model, data, tick):
        frames.append((data.time, data.qpos.copy()))

    callback = capture if args.view else None
    if args.mode == "fixed":
        print(trial(m, args.offset, args.mode, frame=callback))
    else:
        with mj.Renderer(m, 480, 640) as sensor:
            print(trial(m, args.offset, args.mode, sensor, callback,
                        bias_mm=3. if args.bias_mm is None else args.bias_mm))
    if args.view:
        from replay import play
        play(m, args.offset, frames, args.once)


if __name__ == "__main__":
    main()
