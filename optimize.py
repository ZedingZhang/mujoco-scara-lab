"""Week 2. Compare full fixed-coordinate rollouts on paired fixture offsets."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

from arm import ROOT, fixture, trial
from asset_check import faults, inspect
from study import save

OUT = ROOT / "week2"
BASE = (4, 8)
FLARES = (2, 4, 6, 8, 10, 12)
KNEES = (4, 6, 8, 10, 12, 14)
DESIGNS = [(0, 8), *product(FLARES, KNEES)]
MUS = (.3, .5, .7)
GRID = tuple(range(-10, 11))
UNSEEN = tuple(i + .5 for i in range(-10, 10))


def check(m, flare, knee, rail_mu, table_mu):
    errors, measured = inspect(m, flare, knee, rail_mu, table_mu)
    if errors:
        raise ValueError(f"Invalid asset {(flare, knee, rail_mu, table_mu)}: {errors}")
    return measured


def audit():
    configs = set()
    for name in ("screen", "validation", "friction"):
        with (OUT / (name+".csv")).open() as f:
            for r in csv.DictReader(f):
                configs.add((int(r["flare_mm"]), int(r["knee_mm"]), float(r["rail_mu"]),
                             float(r["table_mu"]), float(r["dt_ms"])))
    reports = []
    for flare, knee, rail, table, dt in sorted(configs):
        m = fixture(flare, knee, rail, table, dt)
        measured = check(m, flare, knee, rail, table)
        reports.append(dict(flare_mm=flare, knee_mm=knee, rail_mu=rail, table_mu=table,
                            dt_ms=dt, status="pass", **measured))
    save(OUT / "assets.csv", reports)
    save(OUT / "faults.csv", list(faults(fixture(*BASE, .5, .5, .25))))
    print(len(reports), "models verified; 8 injected faults detected")


def batch(task):
    (flare, knee), rail_mu, table_mu, dt, z, offsets = task
    m = fixture(flare, knee, rail_mu, table_mu, dt)
    check(m, flare, knee, rail_mu, table_mu)
    key = dict(flare_mm=flare, knee_mm=knee, rail_mu=rail_mu, table_mu=table_mu,
               dt_ms=dt, release_z_mm=z)
    return [key | trial(m, x, "fixed", release_z=z/1000) for x in offsets]


def ranking(rows):
    scores = defaultdict(lambda: defaultdict(list))
    for r in rows:
        design = (int(r["flare_mm"]), int(r["knee_mm"]))
        scores[design][float(r["rail_mu"])].append(r)
    if set(scores) != set(DESIGNS):
        raise ValueError("Screen requires the full design grid")
    result = []
    for (f, k), groups in scores.items():
        if set(groups) != set(MUS):
            raise ValueError("Missing friction condition")
        counts = {}
        for mu in MUS:
            group = groups[mu]
            if sorted(float(r["offset_mm"]) for r in group) != list(GRID):
                raise ValueError("Offsets must be complete and unique")
            counts[f"ok_mu_{mu}"] = sum(r["outcome"] == "ok" for r in group)
        result.append(dict(flare_mm=f, knee_mm=k, **counts,
                           worst_ok=min(counts.values()), total_ok=sum(counts.values())))
    # Prefer the best worst-group count, then total, narrower opening, taller straight wall.
    return sorted(result, key=lambda r: (-r["worst_ok"], -r["total_ok"],
                                         r["flare_mm"], -r["knee_mm"]))


def execute(pool, name, tasks):
    rows = [r for group in pool.map(batch, tasks) for r in group]
    save(OUT / (name+".csv"), rows)
    print(name, len(rows), "episodes", flush=True)
    return rows


def run(phase, jobs):
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if phase in ("screen", "all"):
            rows = execute(pool, "screen", product(DESIGNS, MUS, [.5], [.25], [28], [GRID]))
            save(OUT / "ranking.csv", ranking(rows))
        with (OUT / "screen.csv").open() as f:
            top = ranking(csv.DictReader(f))[0]
        winner = top["flare_mm"], top["knee_mm"]
        print("Selected", winner, flush=True)
        if phase in ("validate", "all"):
            # Freeze selection before seeing half-mm offsets or new material pairs.
            pair = [BASE, winner]
            execute(pool, "validation",
                    product(pair, [.4, .6], [.5], [.25, .125], [26, 28, 30], [UNSEEN]))
            execute(pool, "friction",
                    product(pair, MUS, [.3, .5, .7], [.25], [28], [UNSEEN]))
            audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--phase", choices=["screen", "validate", "audit", "all"], default="all")
    args = parser.parse_args()
    if args.phase == "audit":
        audit()
    else:
        run(args.phase, args.jobs)
