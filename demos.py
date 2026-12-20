"""Collect RGB observations and continuous teacher corrections from week 3."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
from PIL import Image

from vision import ROOT, Scene, clean, mj, model, rollout
from study import save

OUT = ROOT / "week4"
N_TRAIN, N_DEV = 1200, 200


def crops(rgb):
    """Two fixed RGB strips around the hover plane and the fiducial, 48x64 total."""
    roi = np.concatenate([rgb[y:y+96, 192:448] for y in (52, 380)])
    return np.asarray(Image.fromarray(roi).resize((64, 48), Image.Resampling.BOX))


def scenes(seed, count):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        x, early, late, bias = rng.uniform([-7, -9, -5, -7], [7, 9, 5, 7])
        occ = str(rng.choice(["clear", "partial", "pulse", "blocked"], p=[.55, .25, .12, .08]))
        yield Scene(x, early, late, bias, occ)


def records():
    for split, n, seed in [("train", N_TRAIN, 401), ("dev", N_DEV, 402)]:
        for i, scene in enumerate(scenes(seed, n)):
            yield split, f"{split}-{i:04}", scene


def collect(tasks):
    m = model()
    episodes, labels, images = [], [], []
    with mj.Renderer(m, 480, 640) as renderer:
        for split, key, scene in tasks:
            frames = {}

            def observe(tick, image):
                if tick:
                    frames[tick] = crops(image)

            result, log = rollout(m, renderer, scene, "servo", observe=observe)
            episodes.append(dict(episode=key, split=split, **asdict(scene), **result))
            for row in log[1:]:
                marker, part = row["marker_mm"], row["part_mm"]
                valid = marker is not None and part is not None
                residual = marker-part if valid else None
                labels.append(dict(episode=key, split=split, **row, valid=int(valid),
                                   residual_mm=residual))
                images.append(frames[round(row["time_s"]*200)])
    return episodes, labels, np.stack(images)


def main(jobs):
    tasks = list(records())
    batches = [list(part) for part in np.array_split(np.arange(len(tasks)), jobs)]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        groups = list(pool.map(collect, [[tasks[i] for i in batch] for batch in batches]))
    episodes = [r for block in groups for r in block[0]]
    labels = [dict(frame=i, **r) for i, r in enumerate(r for block in groups for r in block[1])]
    images = np.concatenate([block[2] for block in groups])
    OUT.mkdir(exist_ok=True)
    save(OUT/"episodes.csv", clean(episodes))
    save(OUT/"labels.csv", clean(labels))
    np.savez_compressed(OUT/"expert.npz", rgb=images)
    print(len(episodes), "rollouts", images.shape, "valid:", sum(r["valid"] for r in labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.jobs <= N_TRAIN + N_DEV:
        parser.error("invalid worker count")
    main(args.jobs)
