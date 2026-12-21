"""Run a three-job order end-to-end without a table of actions or outcomes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import mission as task
import mission_eval as evaluation
from mission_motion import Station, assignment
from study import save


def run(frame, order, affected, policy, faults, out, method):
    import torch

    import vla_model as vm
    from chunk_live import Pipeline
    from mission_model import Planner

    if len(set(order)) != 3:
        raise ValueError("Choose three different colors")
    images = np.load(task.data.OUT / "images.npz")["rgb"]
    processor, net = vm.load(adapter=str(task.OUT / "planner"))
    planner = Planner(processor, net)
    logs, actions = [], []
    m = task.data.cell.model("scara")
    with torch.inference_mode(), task.data.p.mj.Renderer(m, 320, 320) as renderer:
        station = Station(m, Pipeline(), renderer, images)
        station.reset(frame)
        feature = vm.encode(processor, net, station.rgb)
        torch.cuda.synchronize()

        def dispatch(board, color, scenario, binding):
            if board != frame or binding == "truth":
                raise ValueError("Unexpected dispatch")
            slot = (
                assignment(station.scores())[task.COLORS.index(color)]
                if binding == "joint"
                else station.ground(color)
            )
            trial, ticks = station.execute(slot, scenario)
            for tick in ticks:
                actions.append(dict(fault=fault, step=step, **tick))
            return slot, station.layout.index(color), trial

        for fault in faults:
            print(fault, task.instruction(order, policy), flush=True)
            job = evaluation.episode(frame, order, affected, policy, fault, method, dispatch)
            _, question = next(job)
            durations = []
            for step in range(evaluation.LIMIT):
                start = perf_counter()
                state, plan = planner.predict(feature, [question])[0]
                durations.append((perf_counter() - start) * 1000)
                print(step, state, " ".join(plan), flush=True)
                try:
                    _, question = job.send((state, plan))
                except StopIteration as done:
                    summary, rows = done.value
                    print(summary, flush=True)
                    logs.extend(
                        dict(**r, plan_ms=ms) for r, ms in zip(rows, durations, strict=True)
                    )
                    break
    if out:
        out.mkdir(exist_ok=True, parents=True)
        save(out / "live.csv", task.data.p.vision.clean(logs))
        if actions:
            save(out / "live_ticks.csv", task.data.p.vision.clean(actions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, default=352, choices=range(352, 416))
    parser.add_argument("--order", nargs=3, choices=task.COLORS, default=task.ORDERS[20])
    parser.add_argument("--job", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--policy", choices=task.POLICIES, default="flex")
    parser.add_argument("--fault", choices=(*task.FAULTS, "all"), default="busy")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=("vlm", "recheck"), default="vlm")
    args = parser.parse_args()
    run(
        args.frame,
        tuple(args.order),
        args.job - 1,
        args.policy,
        task.FAULTS if args.fault == "all" else (args.fault,),
        args.out,
        args.method,
    )
