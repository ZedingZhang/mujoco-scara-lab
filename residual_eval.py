"""Full RGB + contact benchmark. Branch once from each accepted pre-open state."""
import argparse
import copy
import csv
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from contact import Contact, OUT, load_actor
from hybrid import frozen, policies, run_one, tasks
from study import save
from vision import clean, model, mj

N = 64
CONDITIONS = ("nominal", "mixed", "drift", "friction", "large")
METHODS = ("hybrid", "probe", "fixed", "adaptive", "ppo")


def cases():
    for i, domain, scene, camera in tasks(test_seed=603):
        if i >= N:
            break
        if domain == "nominal":
            yield (i, domain, scene, camera), .5, .05
        if domain == "mixed":
            yield (i, domain, scene, camera), .5, .05
            rng = np.random.default_rng([604, i])
            sign = -1 if i % 2 else 1
            drift = replace(scene, after=sign*rng.uniform(1.1, 9))
            yield (i, "drift", drift, camera), .5, .05
            yield (i, "friction", drift, camera), 1.15, .30
            large = replace(scene, after=sign*rng.uniform(9.5, 12.5))
            yield (i, "large", large, camera), .5, .05


def branch(m, renderer, spec, net, calibration, weights, record=None, repeats=False):
    task, friction, sigma = spec
    i, domain, scene, camera = task
    rails = ((m.geom_bodyid == m.body("slot").id) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH))
    m.geom_friction[rails, 0] = friction
    snapshot = []
    baseline, _ = run_one(m, renderer, task, net, "hybrid", calibration,
                          before_open=lambda d, x: snapshot.append((copy.copy(d), x)))
    key = dict(case=i, domain=domain, occlusion=scene.occlusion, after_mm=scene.after,
               rail_mu=friction, noise_N=sigma, visual_cmd_mm=baseline["final_cmd_mm"])
    rows, steps = [], []
    noise = sigma*np.random.default_rng([605, i]).standard_normal((3, 2))
    for method in (weights if repeats else METHODS):
        if not snapshot:
            if baseline["outcome"] != "reject":
                raise RuntimeError("Unexpected missing state")
            result = dict(method=method, outcome="reject", initial_error_mm=None,
                          release_error_mm=None, final_cmd_mm=baseline["final_cmd_mm"],
                          final_z_mm=baseline["final_z_mm"], probes=0, moves=0, peak_N=0.,
                          sim_s=baseline["sim_s"])
        else:
            state, target = snapshot[0]
            if record is not None:
                record(method, state)
            callback = (lambda d: record(method, d)) if record is not None else None
            sim = Contact(m, state, target, callback)
            if repeats:
                result, log, _ = sim.run("ppo", weights[method], noise=noise)
                result["method"] = method
            else:
                result, log, _ = sim.run(method, weights, noise=noise)
            if method == "hybrid":
                if (result["outcome"] != baseline["outcome"] or
                        abs(result["release_error_mm"]-baseline["release_error_mm"]) > 1e-8 or
                        abs(result["final_z_mm"]-baseline["final_z_mm"]) > 1e-7):
                    raise RuntimeError("Snapshot disagrees with original controller")
            steps.extend(dict(case=i, domain=domain, method=method, **row) for row in log)
        rows.append(dict(**key, **result))
    return rows, steps


def worker(items, repeats=False):
    m, net, cal, weights = model(), policies(["aug"])["aug"], frozen(), load_actor()
    if repeats:
        weights = {"601": weights, "611": load_actor(OUT/"611"), "621": load_actor(OUT/"621")}
    rows, steps = [], []
    with mj.Renderer(m, 480, 640) as renderer:
        for item in items:
            r, l = branch(m, renderer, item, net, cal, weights, repeats=repeats)
            rows.extend(r)
            steps.extend(l)
    return rows, steps


def read(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def scores(runs, methods=METHODS):
    keys = {(int(r["case"]), r["domain"], r["method"]) for r in runs}
    expected = {(i, d, m) for i in range(N) for d in CONDITIONS for m in methods}
    if keys != expected or len(keys) != len(runs):
        raise ValueError("Invalid or incomplete test suite")
    for domain in (*CONDITIONS, "all"):
        for method in methods:
            group = [r for r in runs if domain in ("all", r["domain"]) and r["method"] == method]
            outcomes = Counter(r["outcome"] for r in group)
            released = [r for r in group if r["release_error_mm"] != ""]
            errors = np.abs([float(r["release_error_mm"]) for r in released])
            yield dict(domain=domain, method=method, attempts=len(group), ok=outcomes["ok"],
                       reject=outcomes["reject"], slip=outcomes["slip"], unseated=outcomes["unseated"],
                       success_pct=100*outcomes["ok"]/len(group), releases=len(errors),
                       within=int((errors <= 1).sum()), mae_mm=errors.mean(), p95_mm=np.quantile(errors,.95),
                       avg_s=np.mean([float(r["sim_s"]) for r in group]),
                       max_load_N=max(float(r["peak_N"]) for r in group))


def paired(runs):
    """Resample complete base scripts so the five variants stay paired."""
    ok = {(int(r["case"]),r["domain"],r["method"]): int(r["outcome"]=="ok") for r in runs}
    ix = np.random.default_rng(606).integers(N, size=(10000, N))
    for method in METHODS[:-1]:
        delta = np.array([[ok[i,d,"ppo"]-ok[i,d,method] for d in CONDITIONS] for i in range(N)])
        boot = delta.mean(1)[ix].mean(1)*100
        lo, hi = np.quantile(boot,[.025,.975])
        yield dict(baseline=method, wins=int((delta>0).sum()), losses=int((delta<0).sum()),
                   gain_pp=delta.mean()*100, lo=lo, hi=hi)


def evaluate(jobs, repeats=False):
    methods = ("601", "611", "621") if repeats else METHODS
    items = list(cases())
    runs, steps = [], []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for rows, log in pool.map(worker, [items[j::jobs] for j in range(jobs)], [repeats]*jobs):
            runs.extend(rows)
            steps.extend(log)
            print(len(runs), "trials collected", flush=True)

    def key(r):
        return r["case"], CONDITIONS.index(r["domain"]), methods.index(r["method"])

    prefix = "seed_" if repeats else ""
    save(OUT/(prefix+"runs.csv"), clean(sorted(runs, key=key)))
    if not repeats:
        save(OUT/"contacts.csv", clean(sorted(steps, key=key)))
        save(OUT/"paired.csv", clean(list(paired(runs))))
    save(OUT/(prefix+"scores.csv"), clean(list(scores(read(prefix+"runs"), methods))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--case", type=int, choices=range(N))
    parser.add_argument("--domain", choices=CONDITIONS, default="drift")
    parser.add_argument("--repeats", action="store_true", help="evaluate all three training seeds")
    args = parser.parse_args()
    if args.case is None:
        evaluate(args.jobs, args.repeats)
    else:
        spec = next(item for item in cases() if item[0][:2] == (args.case, args.domain))
        rows, steps = worker([spec], args.repeats)
        for row in clean(rows+steps):
            print(row)
