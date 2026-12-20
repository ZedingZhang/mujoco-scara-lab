"""Paired cross-robot evaluation using the week 7 ROS 2 policy, no motor I/O."""

import argparse
import csv
from time import perf_counter

import numpy as np

import so101 as so
import vision
from arm import settled
from contact import HORIZON
from deployment import Faults, latency, trial
from so101 import OUT, mj
from study import save
from vision import DROP

METHODS = ("hybrid", "recheck", "direct", "stepped", "switch")
N = 42


def cases():
    rng = np.random.default_rng(801)
    for i in range(N):
        drift = (i // 6) * 1.5 * (-1 if i % 2 else 1)
        yield i, vision.Scene(0.0, rng.uniform(-6, 6), rng.uniform(-3, 3), 0.0, "clear", drift)


def grasp(m, record=None, *, ticks=0, require=True):
    a = so.Motion(m, record)
    a.move(40, z=0.0065, wait=10)
    a.move(12, x=so.PICK, wait=6)
    a.move(15, jaw=so.CLOSED + ticks * so.TICK, wait=10)
    a.move(42, z=0.083, wait=10)
    if require and a.d.qpos[8] < 0.060:
        raise RuntimeError("Initial fixture setup failed")
    return a


def hover(a, renderer, scene, link):
    a.move(42, x=DROP, wait=10, slot=DROP + scene.early / 1000)
    target = 0.0
    for stage in range(3):
        rgb = vision.capture(renderer, a.d)
        dx, confidence = link.camera(rgb)
        target, decision = vision.decide_residual(
            "servo", stage, target, dx if confidence >= 0.5 else None
        )
        if decision == "reject":
            return False, None
        if stage < 2:
            a.move(20, x=DROP + target / 1000, wait=8, slot=DROP + (scene.early + scene.late) / 1000)
    a.move(35, z=0.028, wait=10, slot=DROP + (scene.early + scene.late + scene.after) / 1000)
    return True, vision.detect(rgb, 0.0)[0]


def tcp_height(m, q):
    # FK of quantized encoder readings. No object or fixture coordinates.
    d = mj.MjData(m)
    d.qpos[:6] = np.rint(q / so.TICK) * so.TICK
    mj.mj_kinematics(m, d)
    grip = d.body("gripper")
    return 1000 * (grip.xpos + grip.xmat.reshape(3, 3) @ m.site("tcp").pos)[2]


def encode(loads, method):
    if method == "switch":
        return np.where(loads >= 0.5, 3.0, 0.0)
    return loads


def contact(a, method, link, log):
    m, d = a.m, a.d
    ids = [m.body(n).id for n in ("gripper", "moving_jaw_so101_v1")]
    prev_diff = prev_dx = 0.0
    for stage in range(HORIZON):
        peak = 0.0

        def sample(data):
            nonlocal peak
            mj.mj_rnePostConstraint(m, data)
            peak = max(peak, *abs(data.cfrc_ext[ids, 5]))

        if method == "direct":
            a.move(12, z=0.0225, wait=8, sample=sample)
        else:
            a.move(12, z=0.024, wait=5, sample=sample)
            for z in np.linspace(0.0239, 0.0225, 15):
                if max(d.cfrc_ext[ids, 5]) >= 0.5:
                    break
                a.move(1, z=z, wait=2, sample=sample)
        raw = d.cfrc_ext[ids, 5].copy()
        left, right = encode(raw, method)
        height = tcp_height(m, d.qpos[:6])
        dx = link.probe([1, left, right, height, prev_diff, prev_dx, stage])
        a.move(12, z=0.028, wait=6, sample=sample)
        if tcp_height(m, d.qpos[:6]) < 27:
            raise RuntimeError("Probe failed to retract")
        start = a.pose[0]
        command = np.clip(start + dx / 1000, DROP - 0.022, DROP + 0.022)
        prev_dx = (command - start) * 1000
        prev_diff = left - right
        log.append(
            {
                "stage": stage,
                "left_N": raw[0],
                "right_N": raw[1],
                "input_l": left,
                "input_r": right,
                "encoder_z_mm": height,
                "dx_mm": prev_dx,
                "peak_N": peak,
            }
        )
        if abs(prev_dx) < 1e-6:
            break
        a.move(12, x=command, wait=6)


def release(a):
    d = a.d
    carried = d.qpos[8] > 0.022 and abs(d.qpos[6] - a.pose[0]) < 0.004
    a.move(15, jaw=so.OPEN, wait=10)
    checks = []
    a.move(35, z=0.083)
    a.move(50, sample=lambda state: checks.append(settled(state, state.mocap_pos[0, 0])))
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all() or len(checks) != 200:
        raise RuntimeError("Unstable simulation")
    return "slip" if not carried else "ok" if all(checks) else "unseated"


def target(a, renderer, scene, link, methods=METHODS):
    decision = hover(a, renderer, scene, link)
    return branches(a, renderer, link, decision, methods)


def branches(a, renderer, link, decision, methods, cover="clear", shift=0):
    result, probes = [], []
    accepted, reference = decision
    for method in methods:
        arm = a.fork()
        d = arm.d

        def error(d=d):
            return (d.qpos[6] - d.mocap_pos[0, 0]) * 1000

        initial = error() if accepted else None
        log = []
        correction = 0.0
        permit = accepted
        if accepted and method == "recheck":
            rgb = vision.capture(renderer, d, cover)
            if shift:
                rgb = np.roll(rgb, shift, axis=1)
                rgb[:, :shift] = 0
            marker = vision.detect(rgb, 0.0)[0]
            permit = marker is not None and reference is not None
            if permit and abs(marker - reference) > 1:
                goal = np.clip(
                    arm.pose[0] + np.clip(marker - reference, -10, 10) / 1000,
                    DROP - 0.022,
                    DROP + 0.022,
                )
                correction = (goal - arm.pose[0]) * 1000
                arm.move(15, z=0.038, wait=5)
                arm.move(20, x=goal, wait=8)
                arm.move(15, z=0.028, wait=6)
        elif accepted and method != "hybrid":
            contact(arm, method, link, log)
        final = error() if permit else None
        outcome = release(arm) if permit else "reject"
        result.append(
            {
                "method": method,
                "outcome": outcome,
                "initial_error_mm": initial,
                "release_error_mm": final,
                "sim_s": d.time,
                "probes": len(log),
                "moves": int(sum(abs(s["dx_mm"]) > 1e-6 for s in log) + bool(correction)),
                "camera_shift_mm": correction,
                "peak_N": max((s["peak_N"] for s in log), default=None),
            }
        )
        probes.extend(dict(method=method, **row) for row in log)
    return result, probes


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def scores(rows):
    for robot, methods in [("scara", ("hybrid", "ppo")), ("so101", METHODS)]:
        for method in methods:
            group = [r for r in rows if (r["robot"], r["method"]) == (robot, method)]
            if len(group) != N or {int(r["case"]) for r in group} != set(range(N)):
                raise ValueError("Missing or duplicate trial")
            err = np.abs([float(r["release_error_mm"]) for r in group if r["release_error_mm"] != ""])
            peaks = [float(r["peak_N"]) for r in group if r["peak_N"] != ""]
            yield {
                "robot": robot,
                "method": method,
                "n": N,
                "ok": sum(r["outcome"] == "ok" for r in group),
                "reject": sum(r["outcome"] == "reject" for r in group),
                "released": len(err),
                "within": int(sum(err <= 1)),
                "mae_mm": np.mean(err) if len(err) else None,
                "avg_s": np.mean([float(r["sim_s"]) for r in group]),
                "p95_peak_N": np.percentile(peaks, 95) if peaks else None,
                "worst_N": max(peaks, default=None),
            }


def benchmark(link, index=None):
    rows, logs, timings = [], [], []
    start = perf_counter()
    for robot, m in [("scara", vision.model()), ("so101", so.model())]:
        with mj.Renderer(m, 480, 640) as renderer:
            prefix = grasp(m) if robot == "so101" else None
            for i, scene in cases():
                if index is not None and i != index:
                    continue
                key = {"robot": robot, "case": i}
                pos = len(link.timings)
                if robot == "scara":
                    group, _ = trial(m, renderer, (i, "transfer", scene, Faults(i, load_sd=0)), link)
                    group = [r for r in group if r["method"] != "adaptive"]
                else:
                    group, probes = target(prefix.fork(), renderer, scene, link)
                    logs.extend(dict(case=i, **r) for r in probes)
                fields = (
                    "method",
                    "outcome",
                    "initial_error_mm",
                    "release_error_mm",
                    "sim_s",
                    "probes",
                    "moves",
                    "peak_N",
                    "camera_shift_mm",
                )
                rows.extend(
                    dict(
                        **key,
                        early=scene.early,
                        late=scene.late,
                        after=scene.after,
                        **{k: r.get(k) for k in fields},
                    )
                    for r in group
                )
                timings.extend(dict(**key, **r) for r in link.timings[pos:])
                if i % 6 == 5:
                    print(robot, i + 1, "cases", round(perf_counter() - start, 1), "s", flush=True)
    if index is not None:
        for r in vision.clean(rows + logs):
            print(r)
        return
    save(OUT / "runs.csv", vision.clean(rows))
    save(OUT / "probes.csv", vision.clean(logs))
    save(OUT / "timing.csv", vision.clean(timings))
    save(OUT / "scores.csv", vision.clean(list(scores(read("runs")))))
    save(OUT / "latency.csv", vision.clean(list(latency(read("timing")))))
    print((OUT / "scores.csv").read_text(), flush=True)


def stress(link):
    m = so.model()
    rows = []
    with mj.Renderer(m, 480, 640) as renderer:
        prefix = grasp(m)
        for i, scene in cases():
            a = prefix.fork()
            decision = hover(a, renderer, scene, link)
            for mode, cover, shift in (
                ("control", "clear", 0),
                ("shift8", "clear", 8),
                ("shift20", "clear", 20),
                ("blocked", "blocked", 0),
            ):
                group, _ = branches(a, renderer, link, decision, ("recheck",), cover, shift)
                rows.append(dict(case=i, mode=mode, **group[0]))
    save(OUT / "camera.csv", vision.clean(rows))
    jaw_sweep()


def jaw_sweep():
    jaws = []
    for width in (29.8, 29.9, 30.0, 30.1, 30.2):
        m = so.model(width)
        for ticks in range(-2, 3):
            a = grasp(m, ticks=ticks, require=False)
            a.move(42, x=DROP, wait=10)
            d = a.d
            if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
                raise RuntimeError("Unstable grasp")
            jaws.append(
                {
                    "width_mm": width,
                    "offset_ticks": ticks,
                    "cmd_rad": d.ctrl[5],
                    "carried": int(d.qpos[8] > 0.06 and abs(d.qpos[6] - DROP) < 0.004),
                    "x_mm": d.qpos[6] * 1000,
                    "z_mm": d.qpos[8] * 1000,
                }
            )
    save(OUT / "jaw.csv", vision.clean(jaws))


if __name__ == "__main__":
    import rclpy

    from ros_link import Link

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(N))
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.stress and args.case is not None:
        parser.error("--stress requires the full suite")
    rclpy.init()
    node = Link()
    try:
        node.wait_online()
        if args.stress:
            stress(node)
        else:
            benchmark(node, args.case)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
