"""Week 11. Three independent nested sets of SO-101 demonstrations."""

import argparse
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pose_demos as demos
from study import save

OUT = demos.p.ROOT / "week11"
POOLS = (1101, 1102, 1103)
BUDGETS = (10, 50, 100, 200)
METHODS = ("full", "frozen", "joint")
COUNT = max(BUDGETS)
BASE = demos.OUT / "aug.npz"


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def episode(i):
    pool, idx = divmod(i, COUNT)
    rng = np.random.default_rng([POOLS[pool], idx])
    return rng.uniform(-1, 1, 3) * [16, 14, 24], rng.uniform(-1, 1, 3) * [7, 6, 10]


def sample(indices):
    records = demos.collect(indices, robot="so101", scenario=episode)
    for r, _ in records:
        pool, idx = divmod(r["episode"], COUNT)
        r["pool"] = POOLS[pool]
        r["index"] = idx
    return records


def generate(jobs):
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        chunks = [range(i, COUNT * len(POOLS), jobs) for i in range(jobs)]
        pairs = [item for chunk in pool.map(sample, chunks) for item in chunk]
    pairs.sort(key=lambda item: item[0]["frame"])
    if len(pairs) != COUNT * len(POOLS) * 2:
        raise ValueError("Missing expert observations")
    OUT.mkdir(exist_ok=True)
    save(OUT / "labels.csv", demos.p.vision.clean([r for r, _ in pairs]))
    np.savez_compressed(OUT / "so101.npz", rgb=np.stack([im for _, im in pairs]))
    print(f"{len(pairs)} sticker-free frames", flush=True)


def key(method, budget, seed):
    return f"{method}_{budget}_{seed}"


def policies():
    yield "zero", 0, 0
    for method in METHODS:
        for budget in BUDGETS:
            for seed in POOLS:
                yield method, budget, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    generate(parser.parse_args().jobs)
