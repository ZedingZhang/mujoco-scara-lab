"""Paired transfer trials with targeted input ablations and observed contact scoring."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import reflex as r
import reflex_sim as sim
from study import save

ABLATE = {
    "single": ("cross", "combined"),
    "blind": ("center", "offset", "cross", "wall"),
    "no_joints": ("miss", "persistent", "center"),
    "no_instruction": ("center",),
}


def cases():
    for seed in range(12):
        for scene in sim.SCENES:
            for skill in (1, 2) if scene == "center" else (1 + (seed // 2) % 2,):
                for mode, scenes in {"full": sim.SCENES, **ABLATE}.items():
                    if scene in scenes:
                        yield seed, scene, skill, mode


def passed(row):
    if row["scene"] in ("wall", "persistent"):
        return row["status"] == {"wall": "ask_busy", "persistent": "ask_reject"}[row["scene"]]
    if not int(row["delivered"]):
        return False
    if row["scene"] == "center":
        return int(row["side"]) == (1 if int(row["instruction"]) == 1 else -1)
    return True


def summarize(rows, ticks):
    groups, times = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row["scene"], row["mode"]].append(row)
    for t in ticks:
        times[t["scene"], t["mode"]].append(float(t["ms"]))
    for (scene, mode), g in sorted(groups.items()):
        ms = times[scene, mode]
        yield {
            "scene": scene,
            "mode": mode,
            "n": len(g),
            "passed": sum(passed(x) for x in g),
            "delivered": sum(int(x["delivered"]) for x in g),
            "contacts": sum(int(x["contact"]) for x in g),
            "retries": sum(int(x["retries"]) for x in g),
            "asks": sum(x["status"].startswith("ask") for x in g),
            "frames": len(ms),
            "p95_ms": np.percentile(ms, 95),
            "overruns": sum(t > 100 for t in ms),
        }


def run(out):
    import torch

    torch.set_num_threads(1)
    net = r.load()
    m = sim.model()
    rows, ticks = [], []
    out.mkdir(exist_ok=True, parents=True)
    with sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as cam:
        for seed, scene, skill, mode in cases():
            key = {"seed": seed, "scene": scene, "instruction": skill, "mode": mode}
            trial = sim.Transfer(m, cam, net, scene, seed, skill, mode)
            status = trial.grasp()
            if status == "carry":
                status = trial.carry()
            rows.append(dict(**key, **trial.score(status)))
            ticks.extend(dict(**key, **t) for t in trial.log)
            if len(rows) % 24 == 0:
                print(len(rows), "rollouts", flush=True)
    clean = sim.p.vision.clean
    rows, ticks = clean(rows), clean(ticks)
    save(out / "runs.csv", rows)
    save(out / "ticks.csv", ticks)
    save(out / "scores.csv", clean(summarize(rows, ticks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=r.OUT)
    run(parser.parse_args().out)
