"""Execute every waypoint, measure the carried object's XY jerk, then score with week 14."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import chunk_data as c
import continuous_sim as sim
from continuous_data import HIGH, LOW, cell, p
from study import save


def jerk(path):
    # RMS Euclidean norm of the third finite difference at the chunk sample period.
    j = np.diff(path[:, :2], n=3, axis=0) / c.DT**3
    return np.sqrt(np.mean(np.sum(j * j, axis=1)))


def execute(m, robot, shot, spec, goal, raw, record=None, *, update=None):
    """Optionally replace each waypoint using the live branch before interpolation."""
    if raw.shape != (c.K, 3) or not np.isfinite(raw).all():
        raise ValueError("Invalid action chunk")
    if update is not None:
        raw = raw.copy()
    path = np.clip(raw, LOW, HIGH)
    actual = [shot.qpos[6:8].copy() * 1000]

    def transport(a, command):
        assert np.allclose(path[-1], command)
        # First-order hold, 20 simulation ticks per predicted waypoint.
        for k in range(c.K):
            if update is not None:
                point = np.asarray(update(a, k))
                if point.shape != (3,) or not np.isfinite(point).all():
                    raise ValueError("Invalid waypoint update")
                raw[k] = point
                path[k] = np.clip(point, LOW, HIGH)
            target = path[k]
            for j in range(1, 21):
                if (j - 1) % a.period == 0:
                    point = a.pose + (target - a.pose) * ((j - 1 + a.period) / 20)
                    q = p.joint_target(m, robot, point, a.z, a.jaw)
                    if robot == "so101":
                        q = p.so.checked(m, q, a.d.ctrl)
                    a.d.ctrl[:] = q
                p.mj.mj_step(m, a.d, nstep=20)
                if record:
                    record(a.d)
            a.pose = target
            actual.append(a.d.qpos[6:8].copy() * 1000)
        a.move(36)

    result = sim.run(
        m, robot, shot, spec, goal, [(path[-1], 0.0), (p.ZERO, 1.0)], record, transport=transport
    )
    track = np.stack(actual)
    return dict(
        **result,
        clipped=int(np.any(raw != path)),
        jerk=jerk(track),
        cmd_jerk=jerk(np.vstack([p.ZERO, path])),
    ), track


def worker(job):
    robot, groups = job
    m = cell.model(robot)
    specs = list(c.data.specs())
    output = []
    for sid, rows in groups:
        spec = specs[sid]
        shot = sim.prepare(m, robot, spec)
        for row, path in rows:
            goal = c.data.scene(spec)[1][int(row["slot"])]
            try:
                result, track = execute(m, robot, shot, spec, goal, path)
            except Exception as error:
                raise RuntimeError(row) from error
            output.append((dict(**row, **result), track))
    return output


def main(jobs):
    from collections import defaultdict

    batches = defaultdict(list)
    paths = np.load(c.OUT / "plans.npz")["path"]
    for row, path in zip(c.read("index"), paths, strict=True):
        batches[row["robot"], int(row["scene"])].append((row, path))
    tasks = []
    for robot in p.ROBOTS:
        groups = [(i, b) for (r, i), b in batches.items() if r == robot]
        tasks.extend((robot, groups[j::jobs]) for j in range(jobs))
    output = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for batch in pool.map(worker, tasks):
            output.extend(batch)
            print(len(output), "rollouts", flush=True)
    output.sort(key=lambda pair: int(pair[0]["id"]))
    save(c.OUT / "runs.csv", p.vision.clean([r for r, _ in output]))
    np.savez_compressed(c.OUT / "tracks.npz", xy_mm=np.stack([a for _, a in output]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    main(parser.parse_args().jobs)
