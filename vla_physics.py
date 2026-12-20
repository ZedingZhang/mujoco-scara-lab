"""Factor the rollouts by scene and action, without giving state to the model."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vla_cell as c
from study import save


def read(name):
    with (c.OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def prepare(m, robot, spec):
    # Board is physically in place for the full pickup, not teleported after the grasp.
    init = c.p.mj.MjData(m)
    c.setup(m, init, spec)
    for i in range(4):
        m.body("slot" if i == 0 else f"slot{i}").pos[:] = init.mocap_pos[i]
    shot = c.p.pickup(m, robot)
    np.testing.assert_allclose(shot.mocap_pos, init.mocap_pos, atol=1e-8)
    return shot


def run(job):
    robot, indices = job
    m = c.model(robot)
    specs = list(c.scenes())
    records = []
    for i in indices:
        spec = specs[i]
        shot = prepare(m, robot, spec)
        for action in range(4):
            records.append(
                dict(robot=robot, scene=i, split=spec[0], **c.execute(m, robot, shot, spec, action))
            )
    return records


def main(jobs):
    indices = [i for i, s in enumerate(c.scenes()) if s[0] in ("layout", "stress")]
    tasks = [(r, indices[i::jobs]) for i in range(jobs) for r in c.p.ROBOTS]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        results = [r for rows in pool.map(run, tasks) for r in rows]
    results.sort(key=lambda r: (r["robot"], r["scene"], r["action"]))
    save(c.OUT / "physics.csv", c.p.vision.clean(results))
    for robot in c.p.ROBOTS:
        print(robot, sum(r["seated"] for r in results if r["robot"] == robot), "/", len(indices) * 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    main(p.parse_args().jobs)
