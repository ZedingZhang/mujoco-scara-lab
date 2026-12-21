"""Sweep the first visible crossing time without altering the trained policy."""

import argparse
from pathlib import Path

import numpy as np
import torch

import reflex as r
import reflex_sim as sim
from study import save


def run(out, brake, holdout):
    torch.set_num_threads(1)
    net = r.load()
    m = sim.model()
    rows = []
    with sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as cam:
        for onset in range(8, 14):
            seeds = range(20, 28) if holdout else range(12, 20)
            for seed in seeds:
                a = sim.Transfer(m, cam, net, "cross", seed, 1 + (seed // 2) % 2)
                a.cfg["onset"] = onset
                extra = {}
                if holdout:
                    rng = np.random.default_rng([1805, seed, onset])
                    extra = {"speed": rng.uniform(6, 11), "crossing": rng.uniform(12.5, 16.5)}
                    a.cfg.update(extra)
                if a.grasp() != "carry":
                    raise RuntimeError("Unexpected pickup failure")
                status = a.carry(brake=brake)
                seen = next(t for t in a.log if t["span"])
                rows.append(
                    dict(
                        seed=seed,
                        onset=onset,
                        first_x=seen["x_mm"],
                        pauses=len(a.log) - a.k - 1 - int(status != "arrived"),
                        **extra,
                        **a.score(status),
                    )
                )
            print(onset, sum(x["delivered"] for x in rows[-8:]), flush=True)
    if holdout:
        out = out / "holdout"
    out.mkdir(exist_ok=True, parents=True)
    save(out / ("brake.csv" if brake else "stress.csv"), sim.p.vision.clean(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=r.OUT)
    parser.add_argument("--brake", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    run(args.out, args.brake, args.holdout)
