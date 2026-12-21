"""Week 16. Paired MuJoCo tests of instruction changes and fast RGB corrections."""

import argparse
import copy
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter

import numpy as np

import chunk_data as c
import chunk_sim
from continuous_data import cell, p
from study import save

OUT = p.ROOT / "week16"
EVENT = 6  # New request arrives at t=0.6 s, before waypoint 7.
DELAY = 2  # Simulated slow inference, in 100 ms periods.
CONDITIONS = {
    "static": ("frozen", "dual"),
    "move": ("frozen", "dual"),
    "switch": ("frozen", "dual"),
    "both": ("frozen", "slow", "fast", "dual", "raw", "translate"),
}


def cases():
    # One request per held-out board. Counterbalance initial color within each layout.
    for frame, spec in enumerate(c.data.specs()):
        if spec[0] in ("test", "shift"):
            color = spec[-1] % 4
            yield frame, spec, color, (color + 1) % 4


def displacement(goals):
    # Experiment setup only. Translate towards the larger available X margin.
    x = goals[:, 0]
    direction = 1 if c.data.HIGH[0] - x.max() >= x.min() - c.data.LOW[0] else -1
    return np.array([2.5 * direction, 0.0, 0.0])


def progress(k):
    return np.clip((k - EVENT) / 4, 0, 1)


def command(initial, fresh, k, changed, start=EVENT + DELAY):
    """Blend from the old path after accepting the new semantic goal."""
    if not changed:
        return fresh[k]
    w = p.smooth((k + 1 - start) / (c.K - start))
    return initial[k] + w * (fresh[k] - initial[k])


def spectrum(rgb):
    # Saturated fixture pixels remain visible even when part of the board is hidden.
    import torch

    x = rgb.float()
    mask = (x.amax(-1) - x.amin(-1)) > 0.60 * (x.amax(-1) + 20)
    return torch.fft.rfft2(mask.float())


def register(reference, reference_fft, live, previous=(0, 0), history=None):
    """Estimate rigid board translation from RGB, then shift the unobstructed view."""
    import torch

    score = torch.fft.irfft2(spectrum(live) * reference_fft.conj())
    r = 10
    window = torch.roll(score, (r, r), (0, 1))[: 2 * r + 1, : 2 * r + 1]
    peak, index = window.flatten().max(0)
    y, x = divmod(index.item(), 2 * r + 1)
    dx, dy = x - r, y - r
    # Freeze the estimate under deep occlusion or an implausible inter-frame jump.
    visible = (peak >= 0.15 * reference_fft[0, 0].real).item()
    accepted = visible and max(abs(dx - previous[0]), abs(dy - previous[1])) <= 2
    if history is not None:
        # Exploratory recovery: two consecutive visible frames confirm a large jump.
        if visible and history and history[-1] == (dx, dy):
            accepted = True
        history.append((dx, dy) if visible else None)
    if not accepted:
        dx, dy = previous
    return torch.roll(reference, (dy, dx), (0, 1)), dx, dy, accepted


def plan(pipe, image, choice):
    """Reuse the week 14 local CNN and week 15 MLP with a cached language decision."""
    import torch

    import continuous_model as local

    patch = local.crops(image[None])[:, choice]
    residual = pipe.local.visual(patch) * pipe.local.local / c.SCALE
    one_hot = torch.eye(4, device=image.device)[choice : choice + 1]
    base = pipe.profile * pipe.local.anchors[choice]
    return (
        (base + c.SCALE * pipe.actions("mlp", torch.cat([one_hot, residual], 1)))[0].cpu().numpy()
    )


def rollout(
    m,
    shot,
    renderer,
    spec,
    pipe,
    reference,
    choices,
    paths,
    goal,
    drift,
    condition,
    mode,
    *,
    live=None,
    recovery=False,
    late_shift=False,
):
    import torch

    fast = mode in ("dual", "fast", "raw", "translate")
    replan = condition in ("switch", "both") and mode in ("dual", "slow", "raw", "translate")
    reference_fft = spectrum(reference) if fast and mode != "raw" else None
    samples = []
    previous = (0, 0)
    history = deque(maxlen=1) if recovery else None
    transition = EVENT + DELAY
    if live is not None and (mode != "dual" or condition != "both"):
        raise ValueError("Live scheduling requires dual control and both events")

    def update(a, k):
        nonlocal previous
        if not late_shift:
            a.d.mocap_pos[:, :2] = shot.mocap_pos[:, :2] + progress(k) * drift[:2] / 1000
        if live is None:
            changed = replan and k >= transition
            choice = choices[int(changed)]
        else:
            new_choice = live(k)
            changed = new_choice is not None
            choice = new_choice if changed else choices[0]
        start = perf_counter()
        path = paths[0] if live is not None else paths[int(changed)]
        dx = dy = accepted = None
        if fast:
            view = copy.copy(a.d)
            p.mj.mj_forward(m, view)
            renderer.update_scene(view, camera="board")
            rgb = c.data.sensor(renderer.render(), spec, k + 1)
            image = torch.from_numpy(rgb).to(reference.device)
            if mode != "raw":
                image, dx, dy, accepted = register(
                    reference, reference_fft, image, previous, history
                )
                previous = dx, dy
            if mode == "translate":
                # Geometric baseline: nominal board camera, top of socket at 18 mm.
                mm_px = 2 * (365 - 18) * np.tan(np.deg2rad(16)) / 320
                path = path + c.PROFILE[:, None] * np.array([dx, -dy, 0]) * mm_px
            else:
                path = plan(pipe, image, choice)
        point = command(paths[0], path, k, changed, transition if live is None else live.applied)
        elapsed = (perf_counter() - start) * 1000
        samples.append(
            dict(
                k=k,
                choice=choice,
                dx_px=dx,
                dy_px=dy,
                accepted=accepted,
                ms=elapsed,
                **p.fields("cmd", point),
            )
        )
        if live is not None:
            samples[-1].update(live.timing(k))
        if late_shift and k == c.K - 1:
            # Week 17 fault injection, after the final camera sample and before descent.
            a.d.mocap_pos[:, :2] = shot.mocap_pos[:, :2] + drift[:2] / 1000
        return point

    result, _ = chunk_sim.execute(m, "scara", shot, spec, goal + drift, paths[0], update=update)
    return result, samples


def summarize(runs, ticks):
    groups, times = defaultdict(list), defaultdict(list)
    for row in runs:
        groups[row["condition"], row["mode"]].append(row)
    for row in ticks:
        times[row["condition"], row["mode"]].append(float(row["ms"]))
    for (condition, mode), group in groups.items():
        ms = times[condition, mode]
        yield {
            "condition": condition,
            "mode": mode,
            "n": len(group),
            "correct": sum(int(r["choice"]) == int(r["target"]) for r in group),
            "seated": sum(r["outcome"] == "ok" for r in group),
            "within": sum(int(r["within"]) for r in group),
            "median_xy_mm": np.median([float(r["xy_mm"]) for r in group]),
            "mean_jerk": np.mean([float(r["jerk"]) for r in group]),
            "ticks": len(ms),
            "p50_ms": np.median(ms),
            "p95_ms": np.percentile(ms, 95),
            "misses": sum(t > c.DT * 1000 for t in ms),
        }


def run(pipe, out, count, recovery=False):
    import torch

    conditions = CONDITIONS
    if recovery:
        out = out / "recovery"
        conditions = {"both": ("dual", "translate")}
    out.mkdir(exist_ok=True, parents=True)
    images = np.load(c.data.OUT / "images.npz")["rgb"]
    m = cell.model("scara")
    runs, ticks, decisions = [], [], []
    selected = list(cases())[:count]
    with p.mj.Renderer(m, 320, 320) as renderer:
        for j, (frame, spec, first, second) in enumerate(selected):
            shot = chunk_sim.sim.prepare(m, "scara", spec)
            layout, goals = c.data.scene(spec)
            image = images[frame : frame + 1]
            reference = torch.from_numpy(image[0]).cuda()
            if j == 0:
                for _ in range(3):
                    pipe.select(image, c.data.instruction(spec, first)).item()
                    plan(pipe, reference, 0)
                register(reference, spectrum(reference), reference)
                renderer.update_scene(shot, camera="board")
                renderer.render()
            choices, paths = [], []
            for color in (first, second):
                text = c.data.instruction(spec, color)
                start = perf_counter()
                choice = pipe.select(image, text).item()
                ms = (perf_counter() - start) * 1000
                decisions.append(
                    {
                        "frame": frame,
                        "instruction": text,
                        "slot": layout.index(color),
                        "choice": choice,
                        "ms": ms,
                    }
                )
                choices.append(choice)
                paths.append(plan(pipe, reference, choice))
            for condition, modes in conditions.items():
                drift = displacement(goals) if condition in ("move", "both") else p.ZERO
                target = layout.index(second if condition in ("switch", "both") else first)
                for mode in modes:
                    result, samples = rollout(
                        m,
                        shot,
                        renderer,
                        spec,
                        pipe,
                        reference,
                        choices,
                        paths,
                        goals[target],
                        drift,
                        condition,
                        mode,
                        recovery=recovery,
                    )
                    key = {"frame": frame, "condition": condition, "mode": mode}
                    runs.append(
                        dict(
                            **key,
                            split=spec[0],
                            drift_mm=drift[0],
                            target=target,
                            choice=samples[-1]["choice"],
                            **result,
                        )
                    )
                    ticks.extend(dict(**key, **sample) for sample in samples)
            print(j + 1, "boards,", len(runs), "rollouts", flush=True)
    runs, ticks = p.vision.clean(runs), p.vision.clean(ticks)
    for name, rows in (
        ("decisions", decisions),
        ("runs", runs),
        ("ticks", ticks),
        ("scores", summarize(runs, ticks)),
    ):
        save(out / f"{name}.csv", p.vision.clean(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--recovery", action="store_true", help="Test reacquisition in out/recovery"
    )
    parser.add_argument("--count", type=int, choices=range(1, 65), default=64)
    args = parser.parse_args()
    import torch

    from chunk_live import Pipeline

    with torch.inference_mode():
        run(Pipeline(), args.out, args.count, args.recovery)
