"""Execute predicted poses on physical four-socket boards. No model inputs from fixture truth."""

import argparse
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import continuous_data as data
from continuous_data import cell, p
from study import save


def prepare(m, robot, spec):
    init = p.mj.MjData(m)
    data.setup(m, init, spec)
    for i in range(4):
        body = m.body("slot" if i == 0 else f"slot{i}")
        body.pos[:] = init.mocap_pos[i]
        body.quat[:] = init.mocap_quat[i]
    snapshot = p.pickup(m, robot)
    np.testing.assert_allclose(snapshot.mocap_pos, init.mocap_pos)
    np.testing.assert_allclose(snapshot.mocap_quat, init.mocap_quat)
    return snapshot


def pose(row, name):
    return np.array([float(row[name + "_" + axis]) for axis in ("x", "y", "yaw")])


def run(m, robot, shot, spec, goal, actions, record=None, *, transport=None):
    a = p.Branch(m, robot, shot, p.ZERO, record)
    data.setup(m, a.d, spec)
    target = np.array([p.DROP, p.arm.Y]) + goal[:2] / 1000
    status = "hold"
    released = False
    if callable(actions):
        actions = actions(lambda: a.d.qpos[:6].copy())
    for i, (delta, open_prob) in enumerate(actions):
        if not np.isfinite(delta).all() or not np.isfinite(open_prob):
            raise ValueError("Invalid prediction")
        if open_prob >= 0.5:
            if i == 0:
                status = "early_open"
            else:
                released = True
            break
        command = np.clip(a.pose + delta, data.LOW, data.HIGH)
        if i == 0:
            if transport is None:
                a.move(320, pose=command, wait=36)
            else:
                transport(a, command)
            a.move(168, z=p.RELEASE, wait=32)
        else:
            a.move(60, z=38, wait=20)
            a.move(120, pose=command, wait=40)
            a.move(60, z=p.RELEASE, wait=20)
    d = a.d
    error = np.linalg.norm(d.qpos[6:8] - target) * 1000
    R = p.truth(d)
    yaw = abs(p.angle(np.degrees(np.arctan2(R[1, 0], R[0, 0])) - goal[2]))
    held = (
        d.qpos[8] > 0.022
        and np.linalg.norm(d.qpos[6:8] - [p.DROP, p.arm.Y] - a.pose[:2] * 0.001) < 0.004
    )
    if released:
        a.move(60, jaw=p.so.OPEN if robot == "so101" else p.arm.OPEN, wait=40)
        a.move(168, z=p.HEIGHT, wait=28)
        checks = []
        rot = p.rotation(-goal[2])

        def check(d):
            view = copy.copy(d)
            view.mocap_pos[0, :2] = target
            checks.append(p.seated(view, rot))

        a.move(200, check=check)
        status = "slip" if not held else "ok" if len(checks) == 200 and all(checks) else "unseated"
    if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise RuntimeError("Bad rollout")
    return dict(
        **p.fields("final", a.pose),
        xy_mm=error,
        yaw_deg=yaw,
        outcome=status,
        released=int(released),
        within=int(released and held and error <= 1 and yaw <= 1),
        sim_s=d.time,
    )


def unpack(row):
    return [(pose(row, f"step{k}"), float(row[f"open{k}"])) for k in range(int(row["steps"]))]


def worker(job):
    robot, batches = job
    m = cell.model(robot)
    specs = list(data.specs())
    rows = []
    for sid, batch in batches:
        spec = specs[sid]
        shot = prepare(m, robot, spec)
        for row in batch:
            goal = data.scene(spec)[1][int(row["slot"])]
            actions = [(goal, 0.0), (p.ZERO, 1.0)] if row["method"] == "oracle" else unpack(row)
            try:
                result = run(m, robot, shot, spec, goal, actions)
            except Exception as exc:
                raise RuntimeError((robot, sid, row["slot"], row["method"], actions)) from exc
            rows.append(
                dict(
                    robot=robot,
                    frame=row["frame"],
                    scene=sid,
                    slot=row["slot"],
                    split=spec[0],
                    method=row["method"],
                    **result,
                )
            )
    return rows


def suite(jobs, oracle):
    from collections import defaultdict

    batches = defaultdict(list)
    for row in data.read("labels" if oracle else "actions"):
        if row["split"] not in ("test", "shift"):
            continue
        if oracle:
            row["method"] = "oracle"
        batches[row["robot"], int(row["scene"])].append(row)
    tasks = []
    for robot in p.ROBOTS:
        items = [(i, b) for (r, i), b in batches.items() if r == robot]
        tasks.extend((robot, items[j::jobs]) for j in range(jobs))
    results = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for chunk in pool.map(worker, tasks):
            results.extend(chunk)
            print(len(results), "rollouts", flush=True)
    results.sort(key=lambda r: (int(r["frame"]), int(r["slot"]), r["method"]))
    save(data.OUT / ("oracle.csv" if oracle else "runs.csv"), p.vision.clean(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    suite(args.jobs, args.oracle)
