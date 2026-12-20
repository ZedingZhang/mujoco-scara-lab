"""Paired placement and retention under frozen week-11 checkpoints."""

import argparse
import csv
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

import adapt_data as ad
import pose_eval as bench
from study import save

CASES = range(1100, 1112)
DOMAINS = bench.DOMAINS
FRESH = range(1200, 1224)
ROBOTS = bench.p.ROBOTS


@lru_cache(maxsize=1)
def models(specs):
    import torch

    import adapt_train as tr

    torch.set_num_threads(1)
    nets = {}
    for method, budget, seed in specs:
        policy = tr.source.Predictor("aug", weights=tr.path(method, budget, seed))
        nets[ad.key(method, budget, seed)] = policy
    return nets


def trial(m, robot, shot, v, index, spec, specs, record=None):
    nets = models(specs)
    rows = bench.evaluate(m, robot, shot, v, index, spec, nets, record=record, methods=tuple(nets))
    for row, (method, budget, seed) in zip(rows, specs, strict=True):
        if row["method"] != ad.key(method, budget, seed):
            raise RuntimeError("Policy order mismatch")
        row.update(method=method, budget=budget, pool=seed)
        yield row


def worker(args):
    robot, index, domain, specs = args
    m, shot = bench.prepare(robot)
    with bench.p.mj.Renderer(m, 480, 640) as v:
        if domain == "paired":
            stress = next(s for s in bench.scenarios(index) if s[0] == "stress")
            return [
                row
                for name in ("stress", "combined")
                for row in trial(m, robot, shot, v, index, (name, *stress[1:]), specs)
            ]
        return [
            row
            for spec in bench.scenarios(index)
            if domain is None or domain == spec[0]
            for row in trial(m, robot, shot, v, index, spec, specs)
        ]


def stats(rows):
    xy = np.array([float(r["xy_mm"]) for r in rows])
    yaw = np.array([float(r["yaw_deg"]) for r in rows])
    if not np.isfinite(xy + yaw).all():
        raise RuntimeError("Expected all policies to release")
    ok = sum(r["outcome"] == "ok" for r in rows)
    within = int(((xy <= 1) & (yaw <= 1)).sum())
    return {
        "n": len(rows),
        "ok": ok,
        "success_pct": ok * 100 / len(rows),
        "within": within,
        "within_pct": within * 100 / len(rows),
        "mean_xy_mm": xy.mean(),
        "mean_yaw_deg": yaw.mean(),
        "p95_xy_mm": np.quantile(xy, 0.95),
        "p95_yaw_deg": np.quantile(yaw, 0.95),
    }


def summary(rows, heldout=False):
    cases, domains, specs = grid(heldout)
    groups = defaultdict(list)
    expected = {(r, i, d, *spec) for r in ROBOTS for i in cases for d in domains for spec in specs}
    for row in rows:
        robot, i, domain, method, budget, pool = (
            row["robot"],
            int(row["case"]),
            row["domain"],
            row["method"],
            int(row["budget"]),
            int(row["pool"]),
        )
        key = (robot, i, domain, method, budget, pool)
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate run {key}")
        expected.remove(key)
        for d in (domain, "all"):
            groups[robot, d, method, budget, pool].append(row)
    if expected:
        raise ValueError("Missing paired runs")
    overall, individual = [], []
    for robot in ROBOTS:
        for domain in (*domains, "all") if not heldout else domains:
            for method, budget in dict.fromkeys((m, b) for m, b, _ in specs):
                base = {"robot": robot, "domain": domain, "method": method, "budget": budget}
                pooled, results = [], []
                for seed in (0,) if method == "zero" else ad.POOLS:
                    group = groups[robot, domain, method, budget, seed]
                    result = stats(group)
                    pooled.extend(group)
                    results.append(result["success_pct"])
                    individual.append(dict(**base, pool=seed, **result))
                overall.append(
                    dict(**base, **stats(pooled), min_pct=min(results), max_pct=max(results))
                )
    return overall, individual


def grid(heldout):
    if heldout:
        return FRESH, ("stress", "combined"), tuple(s for s in ad.policies() if s[1] in (0, 200))
    return CASES, DOMAINS, tuple(ad.policies())


def paired_effects(rows):
    """Compare matching held-out scripts before and after the workpiece color change."""
    groups = defaultdict(list)
    original = {}
    for row in rows:
        key = tuple(row[k] for k in ("robot", "case", "method", "budget", "pool"))
        if row["domain"] == "stress":
            original[key] = row
    for row in rows:
        if row["domain"] != "combined":
            continue
        key = tuple(row[k] for k in ("robot", "case", "method", "budget", "pool"))
        control = original.pop(key)
        if any(
            row[k] != control[k]
            for k in row
            if k.startswith(("initial_", "drift_", "image_")) or k in ("noise", "roll_deg", "mu")
        ):
            raise ValueError("Unpaired perturbation")
        # Total nominal command envelope for the two decisions, not a reachability test.
        goal = np.array(
            [float(row["initial_" + a]) + float(row["drift_" + a]) for a in ("x", "y", "yaw")]
        )
        outside = (np.abs(goal) > np.minimum(2 * bench.p.LIMIT, bench.p.RANGE)).any()
        for region in ("all", "outside" if outside else "inside"):
            groups[row["robot"], row["method"], region].append(
                (control["outcome"] == "ok", row["outcome"] == "ok")
            )
    if original:
        raise ValueError("Missing color variants")
    return [
        {
            "robot": r,
            "method": m,
            "region": g,
            "n": len(pairs),
            "original_ok": sum(a for a, b in pairs),
            "changed_ok": sum(b for a, b in pairs),
            "lost": sum(a and not b for a, b in pairs),
            "gained": sum(b and not a for a, b in pairs),
        }
        for (r, m, g), pairs in sorted(groups.items())
    ]


def suite(jobs, heldout=False, parts=None):
    cases, domains, specs = grid(heldout)
    prefix = "heldout_" if heldout else ""
    if parts:
        parts.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = {}
        for i in cases:
            for robot in ROBOTS:
                path = parts / f"{prefix}{robot}_{i}.csv" if parts else None
                if path and path.exists():
                    with path.open() as f:
                        rows.extend(csv.DictReader(f))
                else:
                    tasks[pool.submit(worker, (robot, i, "paired" if heldout else None, specs))] = (
                        path
                    )
        for task in as_completed(tasks):
            batch = bench.p.vision.clean(task.result())
            path = tasks[task]
            if path:
                save(path.with_suffix(".tmp"), batch)
                path.with_suffix(".tmp").replace(path)
            rows.extend(batch)
            print(len(rows), "runs", flush=True)
    rows.sort(
        key=lambda r: (
            r["robot"],
            int(r["case"]),
            domains.index(r["domain"]),
            int(r["budget"]),
            r["method"],
            int(r["pool"]),
        )
    )
    overall, individual = summary(rows, heldout)
    if heldout:
        save(ad.OUT / "color_pairs.csv", paired_effects(rows))
    save(ad.OUT / (prefix + "runs.csv"), rows)
    save(ad.OUT / (prefix + "scores.csv"), bench.p.vision.clean(overall))
    save(ad.OUT / (prefix + "by_pool.csv"), bench.p.vision.clean(individual))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=CASES)
    parser.add_argument("--robot", choices=ROBOTS, default="so101")
    parser.add_argument("--domain", choices=DOMAINS, default="clean")
    parser.add_argument("--budget", type=int, choices=ad.BUDGETS, default=50)
    parser.add_argument("--pool", type=int, choices=ad.POOLS, default=ad.POOLS[0])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--parts",
        type=Path,
        help="Resume only with unchanged settings and checkpoints in a dedicated directory",
    )
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    if args.case is None:
        suite(args.jobs, args.heldout, args.parts)
    else:
        if args.heldout:
            parser.error("--case is for the main suite only")
        selected = tuple(
            s for s in ad.policies() if s[0] == "zero" or s[1:] == (args.budget, args.pool)
        )
        for row in worker((args.robot, args.case, args.domain, selected)):
            print(row["method"], row["outcome"], row["xy_mm"], row["yaw_deg"])
