"""Matched physical trials for a workstation that clears the part between dispatches."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

import dual_rate as d
import mission as task
from study import save


def query(color):
    return f"把零件送到{'红绿蓝黄'[task.COLORS.index(color)]}色位置。"


def assignment(scores):
    """Best one-to-one color binding under the VLM scores, without ground truth."""
    return max(
        permutations(range(4)), key=lambda slots: sum(scores[i, s] for i, s in enumerate(slots))
    )


class Station:
    def __init__(self, m, pipe, renderer, images):
        self.pipe, self.renderer, self.images = pipe, renderer, images
        self.m = m
        self.specs = list(task.data.specs())

    def reset(self, frame):
        import torch

        self.spec = self.specs[frame]
        self.shot = d.chunk_sim.sim.prepare(self.m, "scara", self.spec)
        layout, self.goals = task.data.scene(self.spec)
        self.layout = tuple(task.COLORS[i] for i in layout)
        self.rgb = self.images[frame : frame + 1]
        self.reference = torch.from_numpy(self.rgb[0]).cuda()

    def ground(self, color):
        return self.pipe.select(self.rgb, query(color)).item()

    def scores(self):
        return np.stack(
            [self.pipe.scores(self.rgb, query(c))[0].cpu().numpy() for c in task.COLORS]
        )

    def execute(self, slot, scenario):
        path = d.plan(self.pipe, self.reference, slot)
        result, ticks = d.rollout(
            self.m,
            self.shot,
            self.renderer,
            self.spec,
            self.pipe,
            self.reference,
            [slot],
            [path],
            self.goals[slot],
            d.displacement(self.goals),
            "move",
            "frozen" if scenario == "open" else "dual",
            recovery=True,
            late_shift=scenario == "late",
        )
        return result, ticks


def run(out, grounding_only=False):
    import torch

    from chunk_live import Pipeline

    out.mkdir(exist_ok=True, parents=True)
    results, bindings, log = [], [], []
    m = d.cell.model("scara")
    with torch.inference_mode(), d.p.mj.Renderer(m, 320, 320) as renderer:
        station = Station(m, Pipeline(), renderer, np.load(task.data.OUT / "images.npz")["rgb"])
        for frame, _, _ in task.cases():
            station.reset(frame)
            scores = station.scores()
            joint = assignment(scores)
            for i, color in enumerate(task.COLORS):
                bindings.append(
                    dict(
                        frame=frame,
                        color=color,
                        slot=scores[i].argmax(),
                        joint=joint[i],
                        truth=station.layout.index(color),
                        **dict(zip("ABCD", scores[i], strict=True)),
                    )
                )
            if grounding_only:
                continue
            for slot in range(4):
                for scenario in ("move", "late", "open"):
                    result, ticks = station.execute(slot, scenario)
                    key = {"frame": frame, "slot": slot, "scenario": scenario}
                    results.append(dict(**key, **result))
                    log.extend(dict(**key, **t) for t in ticks)
            print(frame, len(results), "physical trials", flush=True)
    for name, rows in [("motion", results), ("grounding", bindings), ("ticks", log)]:
        if rows:
            save(out / f"{name}.csv", d.p.vision.clean(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=task.OUT)
    parser.add_argument("--grounding-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.grounding_only)
