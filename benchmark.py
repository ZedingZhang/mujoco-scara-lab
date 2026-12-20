"""Paired closed-loop geometry vs behaviour cloning on unseen MuJoCo episodes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import multiprocessing as mp

import numpy as np

from demos import OUT, scenes
from study import save
from vision import clean, mj, model, rollout

DOMAINS = ("nominal", "dim", "amber", "shift", "motion")
METHODS = ("geometry", "gain", "plain", "aug")
STRESS_METHODS = METHODS + ("warm",)
N = 60


def cases():
    """Repeat base tasks across shifts to isolate a single change at a time."""
    for i, scene in enumerate(scenes(403, N)):
        for domain in DOMAINS:
            case = scene
            if domain == "motion":
                case = replace(scene, early=scene.early*1.65, late=scene.late*1.65)
            yield i, domain, case


def stress_cases():
    """Fresh scenarios for a post-hoc test of combined shifts and a wider colour mask."""
    for i, scene in enumerate(scenes(404, N)):
        yield i, "combined", replace(scene, early=scene.early*1.65, late=scene.late*1.65)


def sensor_shift(rgb, domain, index):
    # Simulate exposure / electronic crop changes after the clean initial frame.
    if domain == "combined":
        return sensor_shift(sensor_shift(rgb, "dim", index), "shift", index)
    if domain == "dim":
        return (rgb * (.38 + .34 * (index % 10) / 9)).astype(np.uint8)
    if domain == "shift":
        dx = 28 if index % 2 else -28
        dy = 30 if index % 4 < 2 else -30
        return np.pad(rgb, ((30, 30), (28, 28), (0, 0)), mode="edge")[
            30-dy:510-dy, 28-dx:668-dx]
    return rgb


def normalized(rgb):
    """Simple exposure baseline: rescale the brightest channel to 255."""
    return np.clip(rgb.astype(np.float32)*(255/max(1, int(rgb.max()))), 0, 255).astype(np.uint8)


def policies(methods):
    mapping = {}
    if any(name in methods for name in ("plain", "aug")):
        from imitate import Policy, torch
        torch.set_num_threads(1)
        for name in methods:
            if name in ("plain", "aug"):
                mapping[name] = Policy(name)
    return mapping


def episode(m, renderer, task, method, learned, **kwargs):
    idx, domain, scene = task
    color = m.geom("workpiece").rgba
    color[:] = (1., .72, .06, 1.) if domain in ("amber", "combined") else (1., .35, .03, 1.)

    def camera(img):
        shifted = sensor_shift(img, domain, idx)
        return normalized(shifted) if method in ("gain", "warm") else shifted

    hover = learned[method] if method in ("plain", "aug") else None
    result, observations = rollout(m, renderer, scene, "servo", hover=hover,
                                   red_green_ratio=1.0 if method == "warm" else 1.6,
                                   transform=camera, **kwargs)
    result.pop("policy")
    key = dict(case=idx, domain=domain, method=method)
    actions = []
    for row in observations[1:]:
        residual = row.get("residual_mm")
        confidence = row.get("confidence")
        if hover is None:
            marker, part = row["marker_mm"], row["part_mm"]
            if marker is not None and part is not None:
                residual = marker-part
        actions.append(dict(**key, time_s=row["time_s"], residual_mm=residual,
                            confidence=confidence, action=row["action"], target_mm=row["target_mm"]))
    return dict(**key, **asdict(scene), **result), actions


def block(job):
    tasks, methods = job
    learned = policies(methods)
    runs, actions = [], []
    m = model()
    with mj.Renderer(m, 480, 640) as renderer:
        for task in tasks:
            for method in methods:
                result, log = episode(m, renderer, task, method, learned)
                runs.append(result)
                actions.extend(log)
    return runs, actions


def summary(rows):
    for domain in (*DOMAINS, "combined"):
        for method in STRESS_METHODS:
            group = [r for r in rows if r["domain"] == domain and r["method"] == method]
            if not group:
                continue
            if sorted(int(r["case"]) for r in group) != list(range(N)):
                raise ValueError("Incomplete or duplicate case")
            counts = Counter(r["outcome"] for r in group)
            errors = [abs(float(r["release_error_mm"])) for r in group
                      if r["release_error_mm"] not in ("", None)]
            yield dict(domain=domain, method=method, attempts=len(group), ok=counts["ok"],
                       unseated=counts["unseated"], reject=counts["reject"],
                       miss=counts["miss"], slip=counts["slip"],
                       success_pct=100*counts["ok"]/len(group),
                       release_mae_mm=np.mean(errors) if errors else None)


def run(jobs, stress=False):
    tasks = list(stress_cases() if stress else cases())
    methods = STRESS_METHODS if stress else METHODS
    prefix = "stress_" if stress else ""
    runs, actions = [], []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for results, log in pool.map(block, [(tasks[i::jobs], methods) for i in range(jobs)]):
            runs += results
            actions += log

    def order(r):
        return r["case"], (*DOMAINS, "combined").index(r["domain"]), methods.index(r["method"])
    save(OUT/f"{prefix}rollouts.csv", clean(sorted(runs, key=order)))
    save(OUT/f"{prefix}actions.csv", clean(sorted(actions, key=order)))
    save(OUT/f"{prefix}scores.csv", clean(list(summary(runs))))
    print(len(runs), "episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true", help="run the separate combined test")
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--case", type=int, choices=range(N))
    parser.add_argument("--domain", choices=(*DOMAINS, "combined"))
    parser.add_argument("--method", choices=STRESS_METHODS, default="aug")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if args.case is None:
        if args.view or args.jobs < 1:
            parser.error("--view needs --case, and --jobs must be positive")
        if args.domain:
            parser.error("--domain requires --case")
        run(args.jobs, args.stress)
    else:
        if args.stress and args.domain not in (None, "combined"):
            parser.error("--stress uses the combined domain")
        domain = args.domain or ("combined" if args.stress else "nominal")
        tasks = stress_cases() if domain == "combined" else cases()
        task = next(t for t in tasks if t[:2] == (args.case, domain))
        frames = []
        m = model()
        with mj.Renderer(m, 480, 640) as renderer:
            result, log = episode(m, renderer, task, args.method, policies([args.method]),
                                  record=lambda *frame: frames.append(frame))
        for row in clean(log + [result]):
            print(row)
        if args.view:
            from replay import play
            from vision import screen, occluder_at
            play(m, task[2].start, frames, True,
                 decorate=lambda sc, t: screen(sc, occluder_at(task[2], t)))
