"""Validate the full paired grid. Resample boards, preserving all instructions."""

from collections import defaultdict

import numpy as np

import chunk_data as c
from chunk_sim import jerk
from study import save

METHODS = (*c.METHODS, "flow2", "filtered")


def summarize():
    rows, x, _, _ = c.evaluation(("test", "shift"))
    expected = {
        (int(r["frame"]), int(r["slot"]), k): (r, int(xx[:4].argmax()))
        for r, xx in zip(rows, x, strict=True)
        for k in METHODS
    }
    tracks = np.load(c.OUT / "tracks.npz")["xy_mm"]
    groups = defaultdict(list)
    for j, (r, path) in enumerate(zip(c.read("runs"), tracks, strict=True)):
        src, choice = expected.pop((int(r["frame"]), int(r["slot"]), r["method"]))
        if (
            int(r["id"]) != j
            or choice != int(r["choice"])
            or abs(jerk(path) - float(r["jerk"])) > 1e-4
            or any(r[k] != src[k] for k in ("robot", "split", "scene", "instruction"))
        ):
            raise ValueError("Trial mismatch")
        for split in ("all", r["split"]):
            groups[r["robot"], split, r["method"]].append(r)
    if expected:
        raise ValueError("Missing runs")
    metrics, contrasts = [], []
    for robot in c.data.p.ROBOTS:
        for split in ("all", "test", "shift"):
            paired = {}
            for name in METHODS:
                trials = groups[robot, split, name]
                n = len(trials)
                good = sum(r["outcome"] == "ok" for r in trials)
                within = sum(int(r["within"]) for r in trials)
                match = [r for r in trials if r["slot"] == r["choice"]]
                item = {
                    "robot": robot,
                    "split": split,
                    "method": name,
                    "n": n,
                    "correct": len(match),
                    "ok": good,
                    "success_pct": 100 * good / n,
                    "within": within,
                    "within_pct": 100 * within / n,
                    "clipped": sum(int(r["clipped"]) for r in trials),
                }
                for key in ("xy_mm", "yaw_deg", "jerk", "cmd_jerk", "track_mm", "track_deg"):
                    values = [float(r[key]) for r in trials]
                    item["mean_" + key] = np.mean(values)
                    item["median_" + key] = np.median(values)
                    item["p95_" + key] = np.quantile(values, 0.95)
                for key in ("xy_mm", "yaw_deg"):
                    item["correct_" + key] = np.mean([float(r[key]) for r in match])
                metrics.append(item)
                paired[name] = {
                    (int(r["scene"]), int(r["slot"])): [int(r["within"]), float(r["jerk"])]
                    for r in trials
                }
            for ref, method in [
                ("mlp", "act"),
                ("mlp", "flow"),
                ("flow2", "flow"),
                ("flow", "filtered"),
            ]:
                a, b = paired[ref], paired[method]
                diff = np.array([np.subtract(b[k], a[k]) for k in sorted(a)])
                delta = diff.reshape(-1, 4, 2).mean(1) * [100, 1]
                rng = np.random.default_rng(1517)
                boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
                low, high = np.quantile(boot, [0.025, 0.975], axis=0)
                contrasts.append(
                    {
                        "robot": robot,
                        "split": split,
                        "baseline": ref,
                        "method": method,
                        "gains": (diff[:, 0] > 0).sum(),
                        "losses": (diff[:, 0] < 0).sum(),
                        "delta_pp": delta[:, 0].mean(),
                        "low_pp": low[0],
                        "high_pp": high[0],
                        "delta_jerk": delta[:, 1].mean(),
                        "low_jerk": low[1],
                        "high_jerk": high[1],
                    }
                )
    return c.data.p.vision.clean(metrics), c.data.p.vision.clean(contrasts)


def diversity():
    groups = defaultdict(list)
    for r in c.read("modes"):
        groups[r["method"], r["seed"]].append(r)
    metrics = []
    for (method, seed), rows in groups.items():
        draws = sum(int(r["draws"]) for r in rows)
        result = {"method": method, "seed": seed, "requests": len(rows), "draws": draws}
        for k in ("left", "right", "center", "both"):
            result[k + "_pct"] = (
                100 * sum(int(r[k]) for r in rows) / (len(rows) if k == "both" else draws)
            )
        metrics.append(result)
    return c.data.p.vision.clean(metrics)


if __name__ == "__main__":
    scores, effects = summarize()
    save(c.OUT / "scores.csv", scores)
    save(c.OUT / "effects.csv", effects)
    save(c.OUT / "diversity.csv", diversity())
