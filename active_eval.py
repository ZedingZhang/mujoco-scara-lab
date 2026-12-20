"""Week 12 paired, marker-free multi-frame feedback and adaptive inspection."""

import argparse
import copy
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import active as ac
import pose_eval as bench
from active import p
from study import save

MAIN = range(1300, 1324)
EXTRA = range(1400, 1424)
TEST = range(1500, 1524)
HARD = range(1600, 1624)
CHALLENGE = ("combined", "occluded")
METHODS = ("joint", "prior", "round1", "dagger", "burst", "fixed", "motion", "active")
FINAL = (*METHODS, "guard")
GATE = 0.35


def scenarios(index):
    if index in MAIN or index in TEST:
        yield from bench.scenarios(index)
    elif index in EXTRA or index in HARD:
        stress = next(s for s in bench.scenarios(index) if s[0] == "stress")
        for name in CHALLENGE:
            yield (name, *stress[1:])
    else:
        raise ValueError(index)


def configure(m, domain):
    m.geom("workpiece").rgba[1] = 0.54 if domain in ("amber", *CHALLENGE) else 0.35
    walls = (m.geom_bodyid == m.body("slot").id) & (m.geom_type == p.mj.mjtGeom.mjGEOM_MESH)
    mu = 1.15 if domain in ("stress", *CHALLENGE) else 0.5
    m.geom_friction[walls, 0] = mu
    return mu


def frame(a, v, index, spec, stage):
    rgb = p.sensor(ac.demos.render(a.m, a.d, v), spec[-1], 10000 + index, stage)
    if spec[0] == "occluded" and stage == 1:
        u = int(np.random.default_rng([12124, index]).integers(222, 383))
        rgb[175:390, u : u + 54] = [91, 96, 99]
    return ac.features(rgb, a.pose, a.robot)


def fuse(xs, method):
    x = np.stack(xs)
    if method in ("joint", "prior"):
        return (x[0, :3] if method == "joint" else ac.prior(x[0])), None
    pred = ac.predict(x, 1 if method == "round1" else 2)
    per_frame = pred.mean(0)
    # Ensemble and temporal contributions, in mm, mm and degrees.
    sd = np.sqrt(pred.var(0).mean(0) + per_frame.var(0))
    return np.median(per_frame, axis=0), sd


def uncertain(sd):
    return np.linalg.norm(sd[:2]) > GATE or sd[2] > GATE


def continue_after(method, delta, sd, moved):
    if method == "fixed":
        return True
    if method not in ("active", "motion"):
        return False
    large = np.linalg.norm(delta[:2]) > 3 or abs(delta[2]) > 3
    return (moved and large) or (method == "active" and uncertain(sd))


def rollout(initial, v, index, spec, method, mu, record=None):
    a = copy.copy(initial)
    a.d = copy.copy(initial.d)
    a.record = record
    domain, pose, drift, optics = spec
    goal = pose + drift
    identity = {"robot": a.robot, "case": index, "domain": domain, "method": method}
    frames = moves = 0
    logs = []
    pending = None
    for check in range(1, 4):
        xs = []

        def sample(xs=xs):
            nonlocal frames
            if frames:
                a.move(4)
            xs.append(frame(a, v, index, spec, frames + 1))
            frames += 1

        for _ in range(3 if method in ("burst", "fixed", "active", "motion", "guard") else 1):
            sample()
        estimate, sd = fuse(xs, method)
        flagged = sd is not None and uncertain(sd)
        if method in ("active", "guard") and flagged:
            sample()
            sample()
            estimate, sd = fuse(xs, method)
        # Simulator pose is only available to the logger, never to the policy.
        dx, dy, distance, yaw = p.errors(a.d, goal)
        rot = p.truth(a.d)
        err_yaw = p.angle(goal[2] - np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))
        err = np.abs(estimate - [-dx, -dy, err_yaw])
        action = estimate
        if method == "guard" and pending is not None:
            # Only axes with an unfinished step are eligible. Fuse with remaining demand.
            action = np.where(abs(pending) > 1e-6, 0.5 * (estimate + pending), 0.0)
        previous = a.pose.copy()
        moved = ac.correct(a, action)
        pending = action - (a.pose - previous)
        moves += int(moved)
        logs.append(
            dict(
                **identity,
                check=check,
                frames=len(xs),
                moved=int(moved),
                flagged=int(flagged),
                **p.fields("est", estimate),
                **p.fields("sd", sd),
                before_mm=distance,
                before_deg=yaw,
                error_mm=np.linalg.norm(err[:2]),
                error_deg=err[2],
            )
        )
        if method == "guard":
            # If the global command range is exhausted another view cannot add reach.
            room = np.clip(a.pose + pending, -p.RANGE, p.RANGE) - a.pose
            if not moved or (np.linalg.norm(room[:2]) <= 0.45 and abs(room[2]) <= 0.65):
                break
        elif not continue_after(method, estimate, sd, moved):
            break
    dx, dy, xy, yaw = p.errors(a.d, goal)
    outcome = a.release(goal)
    row = dict(
        **identity,
        **p.fields("initial", pose),
        **p.fields("drift", drift),
        image_x=optics[0],
        image_y=optics[1],
        roll_deg=optics[2],
        noise=optics[3],
        mu=mu,
        **p.fields("command", a.pose),
        dx_mm=dx,
        dy_mm=dy,
        xy_mm=xy,
        yaw_deg=yaw,
        outcome=outcome,
        checks=check,
        frames=frames,
        moves=moves,
        sim_s=a.d.time,
    )
    return row, logs


def worker(task):
    robot, index, domain, methods = task
    m, shot = ac.demos.prepare(robot)
    rows, log = [], []
    with p.mj.Renderer(m, 480, 640) as v:
        for spec in scenarios(index):
            if domain and domain != spec[0]:
                continue
            mu = configure(m, spec[0])
            a = ac.start(m, robot, shot, v, index, spec)
            for method in methods:
                row, obs = rollout(a, v, index, spec, method, mu)
                rows.append(row)
                log.extend(obs)
    return p.vision.clean(rows), p.vision.clean(log)


def grid(final):
    return ((*TEST, *HARD), FINAL, "test_") if final else ((*MAIN, *EXTRA), METHODS, "")


def suite(jobs, parts, final):
    indices, methods, prefix = grid(final)
    groups = [[], []]
    if parts:
        parts.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = {}
        for i in indices:
            for r in p.ROBOTS:
                paths = [parts / f"{r}_{i}_{k}.csv" for k in range(2)] if parts else []
                if paths and all(t.exists() for t in paths):
                    for out, path in zip(groups, paths, strict=True):
                        with path.open() as f:
                            out.extend(csv.DictReader(f))
                else:
                    tasks[pool.submit(worker, (r, i, None, methods))] = paths
        for task in as_completed(tasks):
            pair = task.result()
            for path, batch in zip(tasks[task], pair):
                save(path.with_suffix(".tmp"), batch)
                path.with_suffix(".tmp").replace(path)
            for out, batch in zip(groups, pair, strict=True):
                out.extend(batch)
            print(len(groups[0]), "episodes", flush=True)
    for group, name in zip(groups, ("runs", "checks"), strict=True):
        group.sort(
            key=lambda r: (
                r["robot"],
                int(r["case"]),
                r["domain"],
                methods.index(r["method"]),
                int(r.get("check", 0)),
            )
        )
        save(ac.OUT / (prefix + name + ".csv"), group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(*MAIN, *EXTRA, *TEST, *HARD))
    parser.add_argument("--domain", choices=(*bench.DOMAINS, *CHALLENGE))
    parser.add_argument("--robot", choices=p.ROBOTS, default="so101")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--parts", type=Path)
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the independent confirmation suite including the gated strategy",
    )
    args = parser.parse_args()
    if args.case is None:
        suite(args.jobs, args.parts, args.test)
    else:
        rows, _ = worker(
            (args.robot, args.case, args.domain, FINAL if args.case in (*TEST, *HARD) else METHODS)
        )
        if not rows:
            parser.error("Domain outside this case set")
        for r in rows:
            print(r["domain"], r["method"], r["outcome"], r["xy_mm"], r["yaw_deg"], r["checks"])
