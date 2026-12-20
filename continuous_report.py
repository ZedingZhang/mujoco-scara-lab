"""Reconstruct the factorial grid and separate language errors from placement errors."""

from collections import defaultdict

import numpy as np

from continuous_data import OUT, SPLITS, p, read
from continuous_sim import pose
from study import save

METHODS = (
    "discrete",
    "direct",
    "hard",
    "spatial",
    "offset",
    "feedback",
    "encoder",
    "hard_offset",
    "hard_encoder",
    "oracle",
)


def summarize():
    labels = {
        (int(r["frame"]), int(r["slot"])): r for r in read("labels") if r["split"] in SPLITS[2:]
    }
    expected = {(frame, slot, method) for frame, slot in labels for method in METHODS}
    reference = {k: pose(r, "goal") for k, r in labels.items()}
    groups = defaultdict(list)
    for r in read("runs") + read("encoder") + read("hard_encoder") + read("oracle"):
        frame, slot, method = int(r["frame"]), int(r["slot"]), r["method"]
        expected.remove((frame, slot, method))
        label = labels[frame, slot]
        if any(label[k] != r[k] for k in ("robot", "scene", "split")):
            raise ValueError("Unpaired trial")
        delta = pose(r, "final")[:2] - np.stack([reference[frame, i][:2] for i in range(4)])
        r["correct"] = np.linalg.norm(delta, axis=1).argmin() == slot
        groups[r["robot"], r["split"], method].append(r)
        groups[r["robot"], "all", method].append(r)
    if expected:
        raise ValueError("Missing trials")
    metrics = []
    contrasts = []
    for robot in p.ROBOTS:
        for split in ("test", "shift", "all"):
            for method in METHODS:
                rows = groups[robot, split, method]
                n = len(rows)
                ok = sum(r["outcome"] == "ok" for r in rows)
                within = sum(int(r["within"]) for r in rows)
                hit = [r for r in rows if r["correct"]]
                released = [r for r in rows if r["released"] == "1"]
                result = {
                    "robot": robot,
                    "split": split,
                    "method": method,
                    "n": n,
                    "ok": ok,
                    "success_pct": 100 * ok / n,
                    "within": within,
                    "within_pct": 100 * within / n,
                    "correct": len(hit),
                    "releases": len(released),
                    "sim_s": np.mean([float(r["sim_s"]) for r in rows]),
                }
                for k in ("xy_mm", "yaw_deg"):
                    errors = [float(r[k]) for r in released]
                    result["mean_" + k] = np.mean(errors)
                    result["median_" + k] = np.median(errors)
                    result["p95_" + k] = np.quantile(errors, 0.95)
                    result["correct_mean_" + k] = np.mean(
                        [float(r[k]) for r in hit if r["released"] == "1"]
                    )
                metrics.append(result)
            for before, after in [
                ("discrete", "spatial"),
                ("direct", "spatial"),
                ("spatial", "hard"),
                ("offset", "encoder"),
                ("hard_offset", "hard_encoder"),
                ("hard", "hard_encoder"),
            ]:
                matched = defaultdict(dict)
                for method in (before, after):
                    for r in groups[robot, split, method]:
                        matched[int(r["frame"]), int(r["slot"])][method] = int(r["within"])
                diffs = np.array(
                    [matched[k][after] - matched[k][before] for k in sorted(matched)]
                ).reshape(-1, 4)
                # Resample complete boards, always retaining the four paired requests.
                rng = np.random.default_rng(1416)
                per_board = 100 * diffs.mean(1)
                lo, hi = np.quantile(
                    rng.choice(per_board, (10000, len(per_board))).mean(1), [0.025, 0.975]
                )
                contrasts.append(
                    {
                        "robot": robot,
                        "split": split,
                        "baseline": before,
                        "method": after,
                        "frames": len(diffs),
                        "gained": int((diffs > 0).sum()),
                        "lost": int((diffs < 0).sum()),
                        "delta_pp": per_board.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return p.vision.clean(metrics), p.vision.clean(contrasts)


if __name__ == "__main__":
    scores, effects = summarize()
    save(OUT / "scores.csv", scores)
    save(OUT / "effects.csv", effects)
