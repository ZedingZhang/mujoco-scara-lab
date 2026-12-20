"""Roll out each learner, query the privileged visual expert without executing its actions."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import active as ac
from study import save

COUNT = 192


def scenario(round_id, i):
    rng = np.random.default_rng([12121, round_id, i])
    pose = rng.uniform(-1, 1, 3) * [16, 14, 24]
    drift = rng.uniform(-1, 1, 3) * [7, 6, 10]
    optics = (
        (*map(int, rng.integers(-12, 13, 2)), rng.uniform(-3, 3), 8.0) if i % 2 else (0, 0, 0.0, 0.0)
    )
    return "train", pose, drift, optics


def worker(job):
    robot, round_id, indices = job
    m, shot = ac.demos.prepare(robot)
    records = []
    with ac.p.mj.Renderer(m, 480, 640) as v:
        for i in indices:
            spec = scenario(round_id, i)
            index = 20000 + round_id * COUNT + i
            a = ac.start(m, robot, shot, v, index, spec)
            for j in range(2):
                x = ac.observe(a, v, index, spec[-1], j + 1)
                expert = ac.p.estimate(ac.demos.render(m, a.d, v, marked=True), ac.p.RELEASE)
                estimate = x[:3] if round_id == 1 else ac.predict(x, round_id - 1).mean((0, 1))
                if expert is not None:
                    records.append(
                        dict(
                            robot=robot,
                            round=round_id,
                            case=i,
                            stage=j + 1,
                            **dict(zip(ac.FEATURES, x, strict=True)),
                            **ac.p.fields("expert", expert),
                            **ac.p.fields("learner", estimate),
                        )
                    )
                if j == 0 and not ac.correct(a, estimate):
                    break
    return records


def collect(round_id, jobs):
    ac.OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = [(r, round_id, range(i, COUNT, jobs)) for i in range(jobs) for r in ac.p.ROBOTS]
        rows = []
        for batch in pool.map(worker, tasks):
            rows.extend(batch)
            print(len(rows), "labels", flush=True)
    rows.sort(key=lambda r: (r["robot"], r["case"], r["stage"]))
    save(ac.OUT / f"round{round_id}.csv", ac.p.vision.clean(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=(1, 2))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    collect(args.round, args.jobs)
