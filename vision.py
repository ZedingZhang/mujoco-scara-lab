"""Sampled RGB feedback for SCARA placement. All controller distances are in mm."""
import argparse
import math
import os
from collections import deque
from dataclasses import dataclass, asdict
from itertools import product
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MUJOCO_GL", "egl")
if os.getenv("DISPLAY"):
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
import mujoco as mj
import numpy as np

from arm import ROOT, DROP, PICK, OPEN, CLOSED, fixture, ik, trajectory, settled
from study import save

OUT = ROOT / "week3"
POLICIES = ("fixed", "once", "refresh", "relative", "servo", "guarded")
OCCLUSIONS = ("clear", "partial", "pulse", "blocked")
EYES = (800, 910, 1020)  # 4.00, 4.55, 5.10 s
LIMIT = 10.  # maximum X correction per update, mm
GATE = 1.    # maximum observed residual before servo permits descent, mm


@dataclass(frozen=True)
class Scene:
    start: float
    early: float
    late: float
    bias: float
    occlusion: str
    after: float = 0.
    scale: float = 1.


def smooth(u):
    u = min(1., max(0., u))
    return u**3 * (10-15*u+6*u*u)


def position(scene, tick, after_offset=0):
    """Scripted motion of the mocap fixture. Never passed to the controller."""
    return (scene.start + scene.early*smooth((tick-500)/230)
            + scene.late*smooth((tick-810)/80)
            + scene.after*smooth((tick-1030-after_offset)/60))


def occluder_at(scene, time):
    if time < 3.8 or (scene.occlusion == "pulse" and time > 4.25):
        return "clear"
    return scene.occlusion


def screen(sc, cover):
    if cover != "clear":
        # An opaque foreground screen halfway between camera and marker.
        # It is a visual occluder only, with no collision or dynamics.
        top = .0825 if cover == "partial" else .092
        mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_BOX,
                        np.array([.026, .0002, .014]), np.array([DROP, -.175, top-.014]),
                        np.eye(3).ravel(), np.array([.09, .1, .12, 1], np.float32))
        sc.ngeom += 1


def capture(sensor, d, cover="clear"):
    sensor.update_scene(d, camera="inspect")
    screen(sensor.scene, cover)
    return sensor.render()


def detect(image, bias, scale=1., *, red_green_ratio=1.6):
    """From RGB alone, estimate X relative to nominal DROP in the base frame."""
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    marker = (g > 90) & (g > 2*r) & (g > 2*b)
    part = (r > 120) & (r > red_green_ratio*g) & (g > 1.8*b)
    h, w = image.shape[:2]
    focal = .5*h / math.tan(math.radians(17.5))
    # Project along the inspect camera's optical axis. Nominal marker and
    # near-face depths differ. No simulation poses or segmentation IDs used.
    def estimate(mask, depth, least, most):
        cols = np.nonzero(mask)[1]
        if not least <= len(cols) <= most:
            return None
        return float((cols.mean()-(w-1)*.5)*depth/focal*scale + bias)

    return (estimate(marker, 162*.854 + 164*.52, 200, 950),
            estimate(part, 206*.854 + 82.5*.52, 4500, 8500),
            int(marker.sum()), int(part.sum()))


def decide(policy, stage, target, marker, part):
    """Return the next X command and an action, given *only* sensor estimates."""
    residual = None
    if marker is not None and (policy == "refresh" or part is not None):
        residual = marker-target if policy == "refresh" else marker-part
    return decide_residual(policy, stage, target, residual)


def decide_residual(policy, stage, target, residual):
    """Shared action clipping, verification and loss-of-visibility handling."""
    if residual is None:
        if policy in ("servo", "guarded") and stage == 0:
            return target, "retry"
        return target, "reject"
    if stage == 2:
        return target, "permit" if abs(residual) <= GATE else "reject"
    delta = max(-LIMIT, min(LIMIT, residual))
    return max(-22., min(22., target+delta)), "adjust"


def rollout(m, sensor, scene, policy, *, record=None, observe=None, hover=None, transform=None,
            red_green_ratio=1.6, audit=False, before_open=None, delay=0, paced=False):
    """Run servo commands through an optional FIFO and retain the 1 s scoring window."""
    # Queue the two 550 ms hover commands. Delay is in simulated 5 ms ticks.
    if not 0 <= delay < 110 or (delay and policy != "servo"):
        raise ValueError("Expected a servo delay of 0..109 ticks")
    gap = delay if paced else 0
    eyes = [t+i*gap for i, t in enumerate(EYES)]
    extension = 2*gap+delay
    if hover is not None and policy != "servo":
        raise ValueError("A learned hover residual requires the servo schedule")
    if policy not in POLICIES:
        raise ValueError(policy)
    d = mj.MjData(m)
    d.mocap_pos[0, 0] = DROP + scene.start/1000
    d.qpos[:6] = d.ctrl[:] = ik(PICK, .083, OPEN)
    mj.mj_forward(m, d)
    substeps = round(.005/m.opt.timestep)
    if not math.isclose(substeps*m.opt.timestep, .005):
        raise ValueError("Physics step must divide 5 ms")
    log = []

    def look(tick):
        cover = occluder_at(scene, tick*.005)
        # Draw a synchronized copy so observing never changes the physics state.
        view = mj.MjData(m)
        view.qpos[:] = d.qpos
        view.mocap_pos[:] = d.mocap_pos
        mj.mj_forward(m, view)
        img = capture(sensor, view, cover)
        if tick and transform is not None:
            img = transform(img)
        if observe:
            observe(tick, img)
        return img

    def geometric(tick):
        img = look(tick)
        marker, part, green, orange = detect(img, scene.bias, scene.scale,
                                             red_green_ratio=red_green_ratio)
        log.append(dict(time_s=tick*.005, green_px=green, orange_px=orange,
                        marker_mm=marker, part_mm=part))
        return marker, part

    def step(tick, command):
        d.mocap_pos[0, 0] = DROP + position(scene, tick, extension)/1000
        d.ctrl[:] = command
        mj.mj_step(m, d, nstep=substeps)
        if record and tick % 8 == 0:
            record(d.time, d.qpos.copy(), d.mocap_pos.copy())

    target = 0.
    if policy != "fixed":
        target, _ = geometric(0)
        if target is None:
            raise RuntimeError("Expected a visible marker in the clean initial frame")
        log[-1].update(action="plan", target_mm=target)
    planned = target
    for tick, cmd in trajectory(DROP+target/1000):
        step(tick, cmd)
        if tick == 480:
            lifted = d.qpos[8] > .060 and abs(d.qpos[6]-PICK) < .004
        if tick == EYES[0]:
            break

    queue = deque([d.ctrl.copy()]*delay)

    def adjust(tick, prev, goal):
        for j in range(1, 111+gap):
            x = prev + (goal-prev)*smooth(j/80)
            queue.append(ik(DROP+x/1000, .083, CLOSED))
            step(tick+j, queue.popleft())

    rejected = False
    reference = None
    for i, tick in enumerate(eyes):
        prev = target
        feedback = policy in ("servo", "guarded") or (i == 0 and policy in ("refresh", "relative"))
        if not rejected and feedback:
            if hover is None:
                marker, part = geometric(tick)
                target, action = decide(policy, i, target, marker, part)
            else:
                # Neither teacher estimates nor scenario parameters enter the CNN.
                residual, confidence = hover(look(tick))
                if not math.isfinite(residual) or not 0 <= confidence <= 1:
                    raise ValueError("Invalid hover prediction")
                log.append(dict(time_s=tick*.005, residual_mm=residual, confidence=confidence))
                target, action = decide_residual(policy, i, target,
                                                 residual if confidence >= .5 else None)
            if audit:
                # Scoring only, after the controller commits its decision.
                log[-1]["truth_mm"] = float((d.mocap_pos[0, 0]-d.qpos[6])*1000)
            rejected = action == "reject"
            log[-1].update(action=action, target_mm=target)
            if i == 2 and policy == "guarded":
                reference = marker
        if i < 2:
            adjust(tick, prev, target)

    def raised(tick):
        for j in range(1, 151):
            z = .028 + .055*smooth(j/110)
            step(tick+j, ik(DROP+target/1000, z, CLOSED))
        return tick + 150

    def descend(tick):
        for t, cmd in trajectory(DROP+target/1000):
            if 800 < t <= 950:
                step(tick+t-800, cmd)
        return tick + 150

    def still_aligned(tick):
        # Down at release height only compare the marker to the last accepted frame.
        # The part's hover-plane calibration is no longer applicable here.
        marker, _ = geometric(tick)
        accept = marker is not None and abs(marker-reference) <= GATE
        log[-1].update(action="release" if accept else "lift", target_mm=target,
                       part_mm=None)
        return accept

    # Let outstanding targets finish while the final go/no-go travels back.
    for j, cmd in enumerate(queue, 1):
        step(eyes[-1]+j, cmd)
    release_tick = 1170+extension
    recovered = False
    hold = ik(DROP+target/1000, .083, CLOSED)
    if rejected:
        for t in range(1021+extension, release_tick+1):
            step(t, hold)
    else:
        release_tick = descend(1020+extension)
        if policy == "guarded" and not still_aligned(release_tick):
            # One bounded retry. Never translate sideways at release height.
            recovered = True
            t = raised(release_tick)
            marker, part = geometric(t)
            prev = target
            target, action = decide(policy, 1, target, marker, part)
            log[-1].update(action=action, target_mm=target)
            rejected = action == "reject"
            if not rejected:
                adjust(t, prev, target)
                t += 110
                marker, part = geometric(t)
                target, action = decide(policy, 2, target, marker, part)
                log[-1].update(action=action, target_mm=target)
                rejected = action == "reject"
                if not rejected:
                    reference = marker
                    t = descend(t)
                    if not still_aligned(t):
                        rejected = True
                        t = raised(t)
            release_tick = t

    carried = d.qpos[8] > .022 and abs(d.qpos[6]-(DROP+target/1000)) < .004
    release_error = None if rejected else (d.qpos[6]-d.mocap_pos[0, 0])*1000
    if before_open is not None and not rejected:
        before_open(d, target)
    checks = []
    hold = ik(DROP+target/1000, .083, CLOSED)
    for t, cmd in trajectory(DROP+target/1000):
        if t <= 950:
            continue
        step(release_tick+t-950, hold if rejected else cmd)
        if t > 1020:
            checks.append(settled(d, d.mocap_pos[0, 0]))
    if (any(w.number for w in d.warning) or not np.isfinite(d.qpos).all()
            or len(checks) != 200 or not math.isclose(d.time, (release_tick+270)*.005)):
        raise RuntimeError("Invalid rollout")
    if rejected and (d.qpos[8] < .060 or d.ctrl[4] > CLOSED+.0001):
        raise RuntimeError("Rejection did not hold the workpiece")
    outcome = ("miss" if not lifted else "slip" if not carried else "reject" if rejected
               else "ok" if all(checks) else "unseated")
    result = dict(policy=policy, initial_mm=planned, final_cmd_mm=target,
                  recovery=int(recovered), sim_s=d.time,
                  release_error_mm=release_error, final_z_mm=1000*d.qpos[8], outcome=outcome)
    return result, log


def scenarios():
    motions = [(0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)]
    for x, (early, late), bias, occ in product((-6, 0, 6), motions, (-6, 0, 6), OCCLUSIONS):
        yield "grid", Scene(x, early, late, bias, occ)
    # Each random scene is replayed with no motion and two opposite motions after verification.
    rng = np.random.default_rng(20261220)
    for _ in range(20):
        start, early, late, bias, scale = rng.uniform([-7, -9, -5, -7, .97], [7, 9, 5, 7, 1.03])
        for after in (0, -8, 8):
            yield "stress", Scene(start, early, late, bias, "clear", after, scale)

    # Additional unseen drift amplitudes for the frozen controller, not used in tuning.
    rng = np.random.default_rng(20261221)
    for i in range(48):
        start, early, late, bias, scale = rng.uniform([-7, -9, -5, -7, .97], [7, 9, 5, 7, 1.03])
        after = rng.uniform(1.5, 12.) * (-1 if i % 2 else 1)
        yield "holdout", Scene(start, early, late, bias, OCCLUSIONS[i % 3], after, scale)


def model(dt=.25):
    return fixture(6, 4, .5, .5, dt)


def group(tasks):
    m = model()
    runs, frames = [], []
    with mj.Renderer(m, 480, 640) as sensor:
        for idx, (suite, scene) in tasks:
            for policy in POLICIES:
                result, log = rollout(m, sensor, scene, policy)
                runs.append(dict(case=idx, suite=suite, **asdict(scene), **result))
                frames.extend(dict(case=idx, policy=policy, **obs) for obs in log)
    return runs, frames


def clean(rows):
    return [{k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
             for k, v in r.items()} for r in rows]


def sweep(jobs):
    import multiprocessing as mp
    cases = list(enumerate(scenarios()))
    runs, frames = [], []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for results, log in pool.map(group, [cases[i::jobs] for i in range(jobs)]):
            runs += results
            frames += log
    OUT.mkdir(exist_ok=True)
    save(OUT/"runs.csv", clean(sorted(runs, key=lambda r: r["case"])))
    save(OUT/"observations.csv", clean(sorted(frames, key=lambda r: r["case"])))
    print(len(runs), "rollouts,", len(frames), "RGB observations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="regenerate week3 CSV files")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--case", type=int, default=0, help="scenario index from runs.csv")
    parser.add_argument("--policy", choices=POLICIES, default="servo")
    parser.add_argument("--view", action="store_true", help="play one 3D replay")
    args = parser.parse_args()
    if args.sweep:
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        sweep(args.jobs)
        return
    cases = list(scenarios())
    if not 0 <= args.case < len(cases):
        parser.error("invalid case index")
    suite, scene = cases[args.case]
    m = model()
    frames = []
    with mj.Renderer(m, 480, 640) as sensor:
        result, log = rollout(m, sensor, scene, args.policy,
                              record=lambda *frame: frames.append(frame))
    print(suite, scene)
    for row in clean(log + [result]):
        print(row)
    if args.view:
        from replay import play
        play(m, scene.start, frames, True,
             decorate=lambda sc, t: screen(sc, occluder_at(scene, t)))


if __name__ == "__main__":
    main()
