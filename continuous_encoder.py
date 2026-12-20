"""Online joint-feedback ablation, using only the six robot encoders at low height."""

import argparse
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import continuous_data as data
import continuous_sim as sim
from continuous_data import cell, p
from study import save


def tool_pose(m, robot, joints):
    state = p.mj.MjData(m)
    q = np.rint(joints / p.so.TICK) * p.so.TICK if robot == "so101" else joints
    state.qpos[:6] = q
    p.mj.mj_kinematics(m, state)
    if robot == "so101":
        g = state.body("gripper")
        xyz = g.xpos + g.xmat.reshape(3, 3) @ m.site("tcp").pos
        yaw = q[4] - np.pi / 2 - q[0] - 2 * np.arctan2(0.0172091, 0.706897)
    else:
        xyz = state.body("wrist").xpos
        yaw = q[0] + q[1] + q[3]
    return np.r_[(xyz[:2] - [p.DROP, p.arm.Y]) * 1000, np.degrees(yaw)]


@lru_cache(1)
def jaw_weights():
    with np.load(data.OUT / "policy.npz") as weights:
        return [(weights[f"grip.{k}.weight"], weights[f"grip.{k}.bias"]) for k in (0, 2, 4)]


def opening(error, high=False):
    # CPU inference for worker processes. Same SiLU MLP as Policy.opening.
    x = np.r_[np.minimum(np.abs(error), 10), float(high)]
    for i, (w, b) in enumerate(jaw_weights()):
        x = w @ x + b
        if i < 2:
            x = x / (1 + np.exp(-x))
    return 1 / (1 + np.exp(-x.item()))


def online(m, robot, predicted, first, log):
    target = np.clip(predicted, data.LOW, data.HIGH)

    def actions(sense):
        # The actuator executes a disturbed waypoint. Do not pass this waypoint
        # to the correction law. Only the current arm readings are available.
        yield first, opening(target, True)
        for k in range(1, 4):
            current = tool_pose(m, robot, sense())
            delta = target - current
            prob = opening(delta)
            log.append(
                dict(
                    check=k,
                    **p.fields("observed", current),
                    **p.fields("error", delta),
                    open_prob=prob,
                )
            )
            if prob >= 0.5:
                yield p.ZERO, prob
                return
            if k < 3:
                yield np.clip(delta, [-5, -5, -6], [5, 5, 6]), prob

    return actions


def worker(job):
    robot, batches = job
    m = cell.model(robot)
    specs = list(data.specs())
    records, checks = [], []
    for sid, rows in batches:
        spec = specs[sid]
        shot = sim.prepare(m, robot, spec)
        for row in rows:
            goal = data.scene(spec)[1][int(row["slot"])]
            log = []
            if row["method"] == "hard":
                predicted = sim.pose(row, "pred")
                first = np.clip(
                    np.clip(predicted, data.LOW, data.HIGH) + data.disturbance(sid),
                    data.LOW,
                    data.HIGH,
                )
                controller = online(m, robot, predicted, first, log)
                baseline = [(first, 0.0), (p.ZERO, 1.0)]
                uncorrected = sim.run(m, robot, shot, spec, goal, baseline)
            else:
                controller = online(m, robot, sim.pose(row, "pred"), sim.pose(row, "step0"), log)
            result = sim.run(m, robot, shot, spec, goal, controller)
            base = {
                "robot": robot,
                "frame": row["frame"],
                "scene": sid,
                "slot": row["slot"],
                "split": spec[0],
                "method": "hard_encoder" if row["method"] == "hard" else "encoder",
            }
            if row["method"] == "hard":
                records.append({**base, "method": "hard_offset", **uncorrected})
            records.append(dict(**base, **result))
            checks.extend(dict(**base, **entry) for entry in log)
    return records, checks


def main(jobs, hard=False):
    groups = defaultdict(list)
    for row in data.read("actions"):
        if row["method"] == ("hard" if hard else "offset"):
            groups[row["robot"], int(row["scene"])].append(row)
    tasks = []
    for robot in p.ROBOTS:
        items = [(i, b) for (r, i), b in groups.items() if r == robot]
        tasks.extend((robot, items[j::jobs]) for j in range(jobs))
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        combined = list(pool.map(worker, tasks))
    for k, name in enumerate(("encoder", "checks")):
        if hard:
            name = "hard_" + name
        rows = [r for pair in combined for r in pair[k]]
        rows.sort(key=lambda r: (int(r["frame"]), int(r["slot"]), r.get("check", 0)))
        save(data.OUT / (name + ".csv"), p.vision.clean(rows))
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--hard", action="store_true")
    args = parser.parse_args()
    main(args.jobs, args.hard)
