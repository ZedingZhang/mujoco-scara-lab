"""Validate the paired rollout grid and compute script-level uncertainty intervals."""

from collections import defaultdict

import numpy as np

import active as ac
import active_eval as ev
from adapt_eval import stats
from study import save


def within(r):
    return float(r["xy_mm"]) <= 1 and float(r["yaw_deg"]) <= 1


def metric(rows):
    result = stats(rows)
    for k in ("checks", "frames", "moves", "sim_s"):
        result["mean_" + k] = np.mean([float(r[k]) for r in rows])
    for i in (1, 2, 3):
        result[f"n{i}"] = sum(int(r["checks"]) == i for r in rows)
    result["both_and_ok"] = sum(within(r) and r["outcome"] == "ok" for r in rows)
    return result


def summarize(final):
    indices, methods, prefix = ev.grid(final)
    runs, observations = ac.read(prefix + "runs"), ac.read(prefix + "checks")
    expected = {
        (robot, i, spec[0], m)
        for robot in ac.p.ROBOTS
        for i in indices
        for spec in ev.scenarios(i)
        for m in methods
    }

    def key(r):
        return r["robot"], int(r["case"]), r["domain"], r["method"]

    grouped = defaultdict(list)
    checks = defaultdict(list)
    scenes = {}
    for r in observations:
        checks[key(r)].append(r)
    for row in runs:
        tag = key(row)
        expected.remove(tag)
        log = checks.pop(tag)
        if [int(q["check"]) for q in log] != list(range(1, int(row["checks"]) + 1)) or len(log) > 3:
            raise ValueError(tag)
        if any(
            sum(int(q[k]) for q in log) != int(row[n])
            for k, n in [("frames", "frames"), ("moved", "moves")]
        ):
            raise ValueError(tag)
        scene = tuple(
            row[k]
            for k in row
            if k.startswith(("initial_", "drift_", "image_")) or k in ("roll_deg", "noise", "mu")
        )
        if scenes.setdefault(tag[:3], scene) != scene:
            raise ValueError("Mismatched scenes")
        for dom in (tag[2], "hard" if tag[2] in ev.CHALLENGE else "main"):
            grouped[tag[0], dom, tag[3]].append(row)
    if expected or checks:
        raise ValueError("Incomplete episodes")
    scores = []
    effects = []
    risk = []
    for robot in ac.p.ROBOTS:
        for domain in (*ev.bench.DOMAINS, *ev.CHALLENGE, "main", "hard"):
            for method in methods:
                scores.append(
                    dict(
                        robot=robot,
                        domain=domain,
                        method=method,
                        **metric(grouped[robot, domain, method]),
                    )
                )
        for domain in ("main", "hard"):
            pairs = [
                ("prior", "dagger"),
                ("round1", "dagger"),
                ("dagger", "burst"),
                ("motion", "active"),
                ("burst", "active"),
                ("joint", "active"),
            ]
            if final:
                pairs.extend(
                    [("joint", "guard"), ("prior", "guard"), ("active", "guard"), ("burst", "guard")]
                )
            for baseline, method in pairs:
                matched = defaultdict(list)
                for m in (baseline, method):
                    for r in grouped[robot, domain, m]:
                        matched[int(r["case"]), r["domain"]].append(int(within(r)))
                changes = defaultdict(list)
                for (i, _), (before, after) in sorted(matched.items()):
                    changes[i].append(after - before)
                # All variants of one script must stay in the same bootstrap cluster.
                diff = np.array(list(changes.values()))
                per_script = 100 * diff.mean(1)
                rng = np.random.default_rng(12125)
                lo, hi = np.quantile(
                    rng.choice(per_script, (10000, len(diff))).mean(1), [0.025, 0.975]
                )
                effects.append(
                    {
                        "robot": robot,
                        "domain": domain,
                        "baseline": baseline,
                        "method": method,
                        "scripts": len(diff),
                        "gained": int((diff > 0).sum()),
                        "lost": int((diff < 0).sum()),
                        "pp": per_script.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
            for flag in ("0", "1"):
                # Unmodified first 3-frame check, before any adaptive re-sampling.
                group = [
                    q
                    for q in observations
                    if q["robot"] == robot
                    and q["method"] == "burst"
                    and q["check"] == "1"
                    and (q["domain"] in ev.CHALLENGE) == (domain == "hard")
                    and q["flagged"] == flag
                ]
                misses = sum(float(r["error_mm"]) > 1 or float(r["error_deg"]) > 1 for r in group)
                risk.append(
                    {
                        "robot": robot,
                        "domain": domain,
                        "flag": flag,
                        "n": len(group),
                        "misses": misses,
                        "miss_pct": 100 * misses / len(group) if group else None,
                    }
                )
    return {
        prefix + name: ac.p.vision.clean(table)
        for name, table in [("scores", scores), ("effects", effects), ("risk", risk)]
    }


if __name__ == "__main__":
    for final in (False, True):
        for name, table in summarize(final).items():
            save(ac.OUT / (name + ".csv"), table)
