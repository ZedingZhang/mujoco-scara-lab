"""Paired RGB-only SCARA control with held-out calibration of two estimators."""
import argparse
import csv
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from benchmark import normalized, policies
from demos import scenes
from study import save
from vision import ROOT, clean, detect, mj, model, rollout

OUT = ROOT / "week5"
DOMAINS = ("nominal", "optics", "mixed", "unseen")
METHODS = ("warm", "aug", "fallback", "hybrid")
ROLL_METHODS = ("aug", "hybrid", "level_aug", "level_hybrid")
ROLL_DOMAINS = ("mixed", "unseen")
N_CAL, N_TEST = 240, 80


@dataclass(frozen=True)
class Camera:
    seed: int
    green: float = .35
    light: float = 1.
    red_gain: float = 1.
    blue_gain: float = 1.
    blur: float = 0.
    noise: float = 0.
    dx: int = 0
    dy: int = 0
    spot: int = 0
    roll: float = 0.

    def image(self, rgb, stage):
        """Effects apply only to the inspection feed, in order, with paired noise."""
        im = Image.fromarray(rgb)
        if self.spot:
            # Electronic green distractor in the lower strip, independent of object pose.
            x = 320+self.spot
            ImageDraw.Draw(im).ellipse((x-6, 419, x+6, 431), (6, 245, 16))
        if self.dx or self.dy or self.roll:
            im = im.rotate(self.roll, Image.Resampling.BILINEAR, translate=(self.dx, self.dy))
        if self.blur:
            im = im.filter(ImageFilter.GaussianBlur(self.blur))
        if not self.noise and self.light == self.red_gain == self.blue_gain == 1:
            return np.asarray(im)
        a = np.asarray(im, dtype=np.float32)
        a *= self.light * np.array([self.red_gain, 1, self.blue_gain], dtype=np.float32)
        if self.noise:
            rng = np.random.default_rng([self.seed, stage])
            a += self.noise*rng.standard_normal(a.shape, dtype=np.float32)
        return a.clip(0, 255).astype(np.uint8)


def tasks(calibration=False, *, extra=False, test_seed=502):
    """All methods share a scene, material, camera and per-stage noise stream."""
    seed, n = (501, N_CAL) if calibration else (504 if extra else test_seed, N_TEST)
    for i, scene in enumerate(scenes(seed, n)):
        rng = np.random.default_rng([seed, i, 5])
        u = rng.uniform
        base = Camera(seed*1000+i)
        optics = replace(base, green=u(.25, .94), light=u(.40, 1.25),
                         red_gain=u(.72, 1.20), blue_gain=u(.8, 1.25),
                         blur=u(0, 1.6), noise=u(.5, 5))
        mixed = replace(optics, dx=int(rng.integers(-25, 26)), dy=int(rng.integers(-24, 25)),
                        spot=int(rng.choice([-90, 90])) if rng.random() < .35 else 0)
        factor = u(1.2, 1.7)
        moving = replace(scene, early=scene.early*factor, late=scene.late*factor)
        if calibration:
            if i % 3 == 0:
                yield i, "optics", scene, optics
            else:
                yield i, "mixed", moving, mixed
        else:
            if not extra:
                yield i, "nominal", scene, base
                yield i, "optics", scene, optics
            yield i, "mixed", moving, mixed
            yield i, "unseen", moving, replace(mixed, roll=float(rng.choice([-1, 1]))*u(.5, 3.8))


def deskew(rgb):
    """Estimate roll from the bottom edge of the warm horizontal workpiece."""
    im = rgb[:215, 160:480].astype(np.float32)
    contrast = im[:, :, 0]-im[:, :, 2]
    # Locate the central 80 columns of the warm patch without any render metadata.
    cols = np.flatnonzero((contrast > 15).sum(axis=0) >= 32)
    if not 80 <= len(cols) <= 125:
        return rgb, None
    x = np.arange(-40, 40) + int(np.median(cols))
    if x[0] < 0 or x[-1] >= contrast.shape[1]:
        return rgb, None
    stripe = contrast[:, x]
    # Detect the strongest red-to-blue transition along each column.
    fall = stripe[:-4]-stripe[4:]
    peak = np.argmax(fall, axis=0)
    keep = np.abs(peak-np.median(peak)) <= 6
    if keep.sum() < 60:
        return rgb, None
    y = np.arange(len(fall))[:, None]
    weights = np.maximum(0, fall)*(np.abs(y-peak) <= 3)
    edge = (weights*y).sum(axis=0)/np.maximum(weights.sum(axis=0), 1e-6)
    slope = np.polyfit(x[keep], edge[keep], 1)[0]
    angle = float(-np.degrees(np.arctan(slope)))
    if abs(angle) > 5:
        return rgb, None
    fixed = Image.fromarray(rgb).rotate(-angle, Image.Resampling.BILINEAR)
    return np.asarray(fixed), angle


def estimates(rgb, net):
    """Two estimators and quality features. No access to scene identity or truth."""
    img = normalized(rgb)
    marker, part, green, orange = detect(img, 0., red_green_ratio=1.)
    geo = marker-part if marker is not None and part is not None else None
    r, g, b = img.astype(np.int16).transpose(2, 0, 1)
    x = np.nonzero((g > 90) & (g > 2*r) & (g > 2*b))[1]
    spread = float(x.std()) if x.size else 0.
    cnn, visible = net(rgb)
    mirror, _ = net(rgb[:, ::-1].copy())
    brighter, _ = net(img)
    instability = max(abs(cnn+mirror), abs(cnn-brighter))
    geo_bin = ("missing" if geo is None else "wide" if spread > 12 else
               "sparse" if orange < 5500 else "compact")
    cnn_bin = ("hidden" if visible < .5 else "tiny" if green < 200 else
               "weak" if visible < .95 else
               "stable" if instability <= .25 else "medium" if instability <= 1 else "unstable")
    return dict(geo=geo, cnn=cnn, visible=visible, green=green, orange=orange,
                spread=spread, instability=instability, geo_bin=geo_bin, cnn_bin=cnn_bin)


def choose(row, method, cal):
    geo, cnn = row["geo"], row["cnn"]
    if method == "warm" or (method == "fallback" and geo is not None):
        return ("geo", geo, 1.) if geo is not None else ("wait", 0., 0.)
    if method in ("aug", "fallback"):
        return ("cnn" if row["visible"] >= .5 else "wait", cnn, row["visible"])
    if method != "hybrid":
        raise ValueError(method)
    valid = []
    for source in ("geo", "cnn"):
        stats = cal[source].get(row[source+"_bin"])
        if stats and stats["confidence"] >= cal["threshold"]:
            valid.append((source, row[source], stats))
    if not valid:
        return "wait", 0., 0.
    if len(valid) == 2 and abs(geo-cnn) <= 1:
        weights = [v["confidence"] / max(.05, v["mae_mm"])**2 for _, _, v in valid]
        return "blend", float(np.average([geo, cnn], weights=weights)), min(v["confidence"] for _, _, v in valid)
    source, value, stats = max(valid, key=lambda item: (item[2]["confidence"], -item[2]["mae_mm"]))
    return source, value, stats["confidence"]


def run_one(m, renderer, task, net, method, cal=None, *, capture=None, record=None, before_open=None):
    i, domain, scene, camera = task
    m.geom("workpiece").rgba[:] = (1., camera.green, .03, 1.)
    observations = []

    def hover(image):
        rgb = camera.image(image, len(observations))
        if capture is not None:
            capture.append(rgb.copy())
        if method.startswith("level_"):
            rgb, angle = deskew(rgb)
        row = estimates(rgb, net)
        if method.startswith("level_"):
            row["angle_deg"] = angle
        route, delta, score = choose(row, method.removeprefix("level_"), cal)
        observations.append(dict(**row, route=route))
        return delta, score

    result, log = rollout(m, renderer, scene, "servo", hover=hover, audit=True, record=record,
                          before_open=before_open)
    result.pop("policy")
    key = dict(case=i, domain=domain, method=method)
    frames = [dict(**key, **obs, **action) for obs, action in zip(observations, log[1:], strict=True)]
    return dict(**key, **asdict(scene), **asdict(camera), **result), frames


def block(job):
    items, methods, calibration = job
    net = policies(["aug"])["aug"]
    runs, frames = [], []
    m = model()
    with mj.Renderer(m, 480, 640) as renderer:
        for task in items:
            for method in methods:
                run, log = run_one(m, renderer, task, net, method, calibration)
                runs.append(run)
                frames.extend(log)
    return runs, frames


def collect(calibrating, jobs, calibration=None, *, extra=False):
    items = list(tasks(calibrating, extra=extra))
    methods = ("fallback",) if calibrating else (ROLL_METHODS if extra else METHODS)
    runs, frames = [], []
    batches = [(items[i::jobs], methods, calibration) for i in range(jobs)]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        for rows, log in pool.map(block, batches):
            runs += rows
            frames += log

    def key(row):
        return row["case"], DOMAINS.index(row["domain"]), methods.index(row["method"])

    runs, frames = clean(sorted(runs, key=key)), clean(sorted(frames, key=key))
    prefix = "cal_" if calibrating else ("roll_" if extra else "")
    if extra:
        for row in frames:
            row.setdefault("angle_deg", None)
    OUT.mkdir(exist_ok=True)
    save(OUT/(prefix+"runs.csv"), runs)
    save(OUT/(prefix+"frames.csv"), frames)
    print(len(runs), "rollouts,", len(frames), "frames", flush=True)
    return runs, frames


def read(name):
    with (OUT/(name+".csv")).open() as file:
        return list(csv.DictReader(file))


def calibrate():
    # Only the independent seed-501 data enter the reliability table and cut selection.
    frames = read("cal_frames")
    for row in frames:
        for key in ("geo", "cnn", "truth_mm"):
            row[key] = float(row[key]) if row[key] else None
    table = {}
    for source in ("geo", "cnn"):
        table[source] = {}
        bucket = source+"_bin"
        for label in sorted({r[bucket] for r in frames} - {"hidden", "missing"}):
            err = [abs(r[source]-r["truth_mm"]) for r in frames if r[bucket] == label]
            n, good = len(err), sum(e <= 1 for e in err)
            table[source][label] = dict(count=n, good=good, confidence=(good+1)/(n+2),
                                        mae_mm=float(np.mean(err)))
    sweep = []
    for cut in (.50, .70, .80, .85, .90, .95, .97, .99):
        table["threshold"] = cut
        predicted = [(*choose(row, "hybrid", table), row["truth_mm"]) for row in frames]
        errs = [abs(v-y) for route, v, _, y in predicted if route != "wait"]
        within = sum(e <= 1 for e in errs)
        sweep.append(dict(threshold=cut, total=len(frames), used=len(errs), good=within,
                          precision=within/max(1, len(errs))))
    # Most coverage subject to >=97% within tolerance. Break ties conservatively.
    feasible = [row for row in sweep if row["precision"] >= .97]
    table["threshold"] = max(feasible, key=lambda r: (r["used"], r["threshold"]))["threshold"]
    save(OUT/"thresholds.csv", sweep)
    (OUT/"confidence.json").write_text(json.dumps(table, indent=2)+"\n")
    print(table)


def frozen():
    return json.loads((OUT/"confidence.json").read_text())


def scores(runs, frames, domains=DOMAINS, methods=METHODS):
    """Release metrics are conditional. Also compare identical release subsets."""
    from collections import Counter
    keys = {(r["domain"], int(r["case"]), r["method"]) for r in runs}
    expected = {(d, i, m) for d in domains for i in range(N_TEST) for m in methods}
    if keys != expected or len(keys) != len(runs):
        raise ValueError("Missing or duplicated trial")
    released = Counter((r["domain"], r["case"]) for r in runs if r["release_error_mm"] != "")
    for domain in (*domains, "all"):
        for method in methods:
            def belongs(r):
                return r["method"] == method and domain in ("all", r["domain"])

            rows = [r for r in runs if belongs(r)]
            obs = [f for f in frames if belongs(f)]
            count = Counter(r["outcome"] for r in rows)
            routes = Counter(f["route"] for f in obs)
            errs = [abs(float(r["release_error_mm"])) for r in rows if r["release_error_mm"]]
            common = [abs(float(r["release_error_mm"])) for r in rows
                      if released[r["domain"], r["case"]] == len(methods)]
            measured = [abs(float(f["truth_mm"])-float(f["residual_mm"])) for f in obs
                        if f["route"] != "wait"]
            yield dict(domain=domain, method=method, trials=len(rows), ok=count["ok"],
                       reject=count["reject"], unseated=count["unseated"],
                       miss=count["miss"], slip=count["slip"], pct=count["ok"]*100/len(rows),
                       releases=len(errs), mae_mm=np.mean(errs) if errs else None,
                       p95_mm=np.quantile(errs, .95) if errs else None,
                       over_1mm=sum(v > 1 for v in errs), common=len(common),
                       common_mae_mm=np.mean(common) if common else None,
                       used=len(measured), within_1mm=sum(v <= 1 for v in measured),
                       geo=routes["geo"], cnn=routes["cnn"], blend=routes["blend"],
                       wait=routes["wait"])


def paired(runs):
    """Bootstrap by base script. Each draw keeps every condition and strategy together."""
    ok = {(int(r["case"]), r["domain"], r["method"]): int(r["outcome"] == "ok") for r in runs}
    ix = np.random.default_rng(503).integers(N_TEST, size=(10000, N_TEST))
    for domain in (*DOMAINS, "all"):
        domains = DOMAINS if domain == "all" else (domain,)
        for baseline in METHODS[:-1]:
            diffs = np.array([[ok[i, d, "hybrid"] - ok[i, d, baseline] for d in domains]
                              for i in range(N_TEST)])
            sample = diffs.mean(1)[ix].mean(1)*100
            low, high = np.quantile(sample, [.025, .975])
            yield dict(domain=domain, baseline=baseline, wins=int((diffs > 0).sum()),
                       losses=int((diffs < 0).sum()), delta_pp=diffs.mean()*100, lo=low, hi=high)


def report(extra=False):
    if extra:
        table = scores(read("roll_runs"), read("roll_frames"), ROLL_DOMAINS, ROLL_METHODS)
        save(OUT/"roll_scores.csv", clean(list(table)))
        return
    runs = read("runs")
    save(OUT/"scores.csv", clean(list(scores(runs, read("frames")))))
    save(OUT/"paired.csv", clean(list(paired(runs))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true", help="independent roll compensation study")
    group.add_argument("--calibrate", action="store_true", help="rebuild calibration only")
    parser.add_argument("--case", type=int, choices=range(N_TEST))
    parser.add_argument("--domain", choices=DOMAINS, default="mixed")
    parser.add_argument("--method", choices=tuple(dict.fromkeys(METHODS + ROLL_METHODS)), default="hybrid")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (args.view and args.case is None) or (args.calibrate and args.case is not None):
        parser.error("Use positive --jobs, --view with --case, and --calibrate alone.")
    if args.calibrate:
        collect(True, args.jobs)
        calibrate()
    elif args.case is None:
        collect(False, args.jobs, frozen(), extra=args.extra)
        report(args.extra)
    else:
        if (args.extra and (args.domain not in ROLL_DOMAINS or args.method not in ROLL_METHODS)
                or not args.extra and args.method not in METHODS):
            parser.error("Incompatible domain or method for this suite")
        task = next(t for t in tasks(extra=args.extra) if t[:2] == (args.case, args.domain))
        m, frames = model(), []
        with mj.Renderer(m, 480, 640) as renderer:
            run, log = run_one(m, renderer, task, policies(["aug"])["aug"], args.method,
                               frozen(), record=lambda *r: frames.append(r))
        for r in clean(log+[run]):
            print(r)
        if args.view:
            from replay import play
            from vision import screen, occluder_at
            play(m, task[2].start, frames, True,
                 decorate=lambda sc, t: screen(sc, occluder_at(task[2], t)))


if __name__ == "__main__":
    main()
