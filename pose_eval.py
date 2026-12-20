"""Week 10. Paired closed-loop trials after freezing the three SCARA policies."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import planar as p
import silhouette
from pose_demos import OUT, prepare, render
from study import save

METHODS = ("teacher", "contour", "plain", "aug", "mask")
DOMAINS = ("clean", "optics", "amber", "stress")
N = 24
CHECK = ("contour", "mask", "fallback")
FRESH = 48


def scenarios(i):
    rng = np.random.default_rng([1010, i])
    pos = rng.uniform(-1, 1, 3) * [16, 14, 24]
    drift = rng.uniform(-1, 1, 3) * [7, 6, 10]
    clear = (0, 0, 0.0, 0.0)
    optics = (*map(int, rng.integers(-12, 13, 2)), rng.uniform(-3, 3), 8.0)
    yield "clean", pos, drift, clear
    yield "optics", pos, drift, optics
    yield "amber", pos, drift, clear
    yield "stress", pos * np.array([1.35, 1.35, 1.4]), drift, optics


def policies():
    import torch

    from pose_train import VARIANTS, Predictor

    torch.set_num_threads(1)
    return {k: Predictor(k) for k in VARIANTS}


def evaluate(m, robot, shot, v, i, spec, nets, record=None, inspect=None, methods=METHODS):
    domain, _initial, _drift, optics = spec
    m.geom("workpiece").rgba[1] = 0.54 if domain in ("amber", "combined") else 0.35
    walls = (m.geom_bodyid == m.body("slot").id) & (m.geom_type == p.mj.mjtGeom.mjGEOM_MESH)
    mu = 1.15 if domain in ("stress", "combined") else 0.5
    m.geom_friction[walls, 0] = mu
    for method in methods:
        routes = []

        def observe(d, stage, z, method=method, routes=routes):
            rgb = render(m, d, v, marked=method == "teacher")
            rgb = p.sensor(rgb, optics, 10000 + i, stage)
            route = method
            if method == "teacher":
                pred = p.estimate(rgb, z)
            elif method in ("contour", "fallback"):
                pred = silhouette.estimate(rgb, z)
                route = "contour"
                if pred is None and method == "fallback":
                    route = "mask"
                    pred = nets["mask"](rgb)
            else:
                pred = nets[method](rgb)
            if pred is not None and (pred.shape != (3,) or not np.isfinite(pred).all()):
                raise ValueError("Invalid pose prediction")
            routes.append(route)
            if inspect:
                inspect(method, stage, rgb, pred)
            return rgb, pred

        def track(_, d, method=method):
            record(method, d)

        (row,) = p.run(
            m,
            robot,
            shot,
            v,
            i,
            spec,
            observe=observe,
            methods=("servo",),
            record=track if record else None,
        )
        row.update(method=method, mu=mu, green=float(m.geom("workpiece").rgba[1]))
        if methods == CHECK:
            row["routes"] = "+".join(routes)
        yield row


def worker(args):
    robot, indices, domain = args
    nets = policies()
    m, shot = prepare(robot)
    rows = []
    with p.mj.Renderer(m, 480, 640) as v:
        for i in indices:
            for spec in scenarios(i):
                fresh = domain == "heldout"
                if domain is None or spec[0] == domain or (fresh and spec[0] == DOMAINS[i % 4]):
                    try:
                        rows.extend(
                            evaluate(
                                m, robot, shot, v, i, spec, nets, methods=CHECK if fresh else METHODS
                            )
                        )
                    except Exception as e:
                        raise RuntimeError((robot, i, spec[0])) from e
    return rows


def summary(rows, fresh=False):
    methods = CHECK if fresh else METHODS
    keys = {(r["robot"], int(r["case"]), r["domain"], r["method"]) for r in rows}
    expected = {
        (robot, i, domain, method)
        for robot in p.ROBOTS
        for i in range(N)
        for domain in DOMAINS
        for method in METHODS
    }
    if fresh:
        expected = {
            (r, i, DOMAINS[i % 4], k)
            for r in p.ROBOTS
            for i in range(100, 100 + FRESH)
            for k in CHECK
        }
    if keys != expected or len(keys) != len(rows):
        raise ValueError("Incomplete paired evaluation")
    for robot in p.ROBOTS:
        for domain in (*DOMAINS, "all"):
            for method in methods:
                group = [
                    r
                    for r in rows
                    if r["robot"] == robot
                    and domain in ("all", r["domain"])
                    and r["method"] == method
                ]
                released = [r for r in group if r["xy_mm"] not in (None, "")]
                xy = np.array([float(r["xy_mm"]) for r in released])
                yaw = np.array([float(r["yaw_deg"]) for r in released])
                ok = sum(r["outcome"] == "ok" for r in group)
                yield {
                    "robot": robot,
                    "domain": domain,
                    "method": method,
                    "n": len(group),
                    "ok": ok,
                    "success_pct": 100 * ok / len(group),
                    "released": len(xy),
                    "reject": len(group) - len(xy),
                    "within": int(((xy <= 1) & (yaw <= 1)).sum()),
                    "mean_xy_mm": xy.mean() if len(xy) else None,
                    "mean_yaw_deg": yaw.mean() if len(yaw) else None,
                    "p95_xy_mm": np.quantile(xy, 0.95) if len(xy) else None,
                    "p95_yaw_deg": np.quantile(yaw, 0.95) if len(yaw) else None,
                }


def suite(jobs, fresh=False):
    indices = range(100, 100 + FRESH) if fresh else range(N)
    methods = CHECK if fresh else METHODS
    rows = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = [
            pool.submit(worker, (robot, indices[i::jobs], "heldout" if fresh else None))
            for robot in p.ROBOTS
            for i in range(jobs)
        ]
        for task in as_completed(tasks):
            rows.extend(task.result())
            print(len(rows), "results", flush=True)
    rows.sort(
        key=lambda r: (r["robot"], r["case"], DOMAINS.index(r["domain"]), methods.index(r["method"]))
    )
    rows = p.vision.clean(rows)
    scores = p.vision.clean(list(summary(rows, fresh)))
    prefix = "heldout_" if fresh else ""
    save(OUT / (prefix + "runs.csv"), rows)
    save(OUT / (prefix + "scores.csv"), scores)
    for s in scores:
        if s["domain"] == "all":
            print(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(N))
    parser.add_argument("--jobs", type=int, default=6, choices=range(1, N + 1))
    parser.add_argument("--domain", choices=DOMAINS, default="clean")
    parser.add_argument("--robot", choices=p.ROBOTS, default="so101")
    parser.add_argument("--heldout", action="store_true")
    args = parser.parse_args()
    if args.heldout and args.case is not None:
        parser.error("--heldout runs the entire additional suite")
    if args.case is not None:
        for r in p.vision.clean(worker((args.robot, [args.case], args.domain))):
            print(r)
    else:
        suite(args.jobs, args.heldout)
