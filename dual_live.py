"""Pace the SCARA transport at 10 Hz and issue a real asynchronous VLM request."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

import dual_rate as d
from study import save


class Schedule:
    """One change of instruction. The fast loop never waits on an unfinished request."""

    def __init__(self, pool, select, clock=perf_counter, wait=sleep):
        self.pool, self.select = pool, select
        self.clock, self.wait = clock, wait
        self.future = self.choice = self.applied = None

    def request(self):
        return self.select(), self.clock()

    def __call__(self, k):
        if k == 0:
            self.origin = self.clock()
        self.wait(max(0, self.origin + k * d.c.DT - self.clock()))
        if k == d.EVENT:
            self.sent = self.clock()
            self.future = self.pool.submit(self.request)
        if self.future is not None and self.applied is None:
            if self.future.done():
                self.choice, received = self.future.result()
                self.vlm_ms = (received - self.sent) * 1000
                self.applied = k
            elif k >= 10:
                # Never descend if fewer than six waypoints would remain for redirection.
                raise TimeoutError("No new destination by t=1.0 s")
        return self.choice

    def timing(self, k):
        return {"ready_ms": (self.clock() - self.origin - k * d.c.DT) * 1000}


def run(pipe, out):
    import torch

    out.mkdir(parents=True, exist_ok=True)
    images = np.load(d.c.data.OUT / "images.npz")["rgb"]
    m = d.cell.model("scara")
    rows, log = [], []
    cases = list(d.cases())
    with ThreadPoolExecutor(max_workers=1) as pool, d.p.mj.Renderer(m, 320, 320) as renderer:
        for j in range(8):
            frame, spec, first, second = cases[8 * j + j // 2]
            shot = d.chunk_sim.sim.prepare(m, "scara", spec)
            layout, goals = d.c.data.scene(spec)
            rgb = images[frame : frame + 1]
            reference = torch.from_numpy(rgb[0]).cuda()

            @torch.inference_mode()
            def select(text, image=rgb):
                return pipe.select(image, text).item()

            initial = d.c.data.instruction(spec, first)
            revised = d.c.data.instruction(spec, second)
            choice = select(initial)
            path = d.plan(pipe, reference, choice)
            if j == 0:
                pool.submit(select, initial).result()
                d.register(reference, d.spectrum(reference), reference)
                renderer.update_scene(shot, camera="board")
                renderer.render()
            schedule = Schedule(pool, lambda fn=select, text=revised: fn(text))
            target = layout.index(second)
            row = {
                "frame": frame,
                "initial": initial,
                "revised": revised,
                "target": target,
                "first_choice": choice,
                "choice": None,
                "vlm_ms": None,
                "applied_k": None,
                "max_ready_ms": None,
                "misses": None,
                "outcome": "timeout",
                "within": 0,
            }
            try:
                result, samples = d.rollout(
                    m,
                    shot,
                    renderer,
                    spec,
                    pipe,
                    reference,
                    [choice],
                    [path],
                    goals[target],
                    d.displacement(goals),
                    "both",
                    "dual",
                    live=schedule,
                )
            except TimeoutError:
                schedule.future.result()  # Drain the worker outside the aborted rollout.
            else:
                ready = [s["ready_ms"] for s in samples]
                row.update(
                    choice=schedule.choice,
                    vlm_ms=schedule.vlm_ms,
                    applied_k=schedule.applied,
                    max_ready_ms=max(ready),
                    misses=sum(t > d.c.DT * 1000 for t in ready),
                    outcome=result["outcome"],
                    within=result["within"],
                )
                log.extend(dict(frame=frame, **s) for s in samples)
            rows.append(row)
            print(row, flush=True)
    save(out / "live.csv", d.p.vision.clean(rows))
    if log:
        save(out / "live_ticks.csv", d.p.vision.clean(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=d.OUT)
    args = parser.parse_args()
    import torch

    from chunk_live import Pipeline

    with torch.inference_mode():
        run(Pipeline(), args.out)
