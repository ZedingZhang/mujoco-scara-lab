"""Run the same physical work orders with an interactive VLM or the SmolVLM baseline."""

import argparse
import secrets
from pathlib import Path

import numpy as np

import astra_session as session
import mission as task
import reflex as r
import reflex_live as live
import reflex_sim as sim
from mission_motion import Station, assignment
from study import save

HOLD_MS = 200


def baseline(pipe, images):
    """Run the two original adapters. Cache only predictions from the initial RGB."""
    import vla_model as vm
    from mission_model import Planner
    from mission_motion import query

    processor, base = vm.load(adapter=str(task.OUT / "planner"))
    planner = Planner(processor, base)
    features, mappings = [], []
    for rgb in images:
        features.append(vm.encode(processor, base, rgb[None]))
        scores = np.stack([pipe.scores(rgb[None], query(c))[0].cpu().numpy() for c in task.COLORS])
        mappings.append((scores.argmax(1), assignment(scores)))

    def predict(i, turn, policy, joint):
        _, order, memory, receipt = turn
        state, commands = planner.predict(
            features[i], [task.prompt(order, policy, memory, receipt)]
        )[0]
        first = commands[0]
        slot = None
        if first in order:
            recheck = joint or state[order.index(first)] == "F"
            slot = int(mappings[i][int(recheck)][task.COLORS.index(first)])
        return state, commands, slot, None

    return predict, mappings


def simulate(cases, images, out, method, replay, hold_ms):
    import torch

    from chunk_live import Motion, Pipeline

    torch.set_num_threads(1)
    remote = method in ("session", "replay")
    pipe = Motion(("mlp",)) if remote else Pipeline()
    if not remote:
        predict, mappings = baseline(pipe, images)
    elif replay is None:
        print(session.GUIDE, flush=True)
    net = r.load()
    m = sim.model()
    orders, events, ticks = [], [], []
    boards = [None] * len(cases)
    with (
        sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as cam,
        sim.mj.Renderer(m, 320, 320) as renderer,
    ):
        runners, turns, stations = {}, {}, {}
        specs = [case["spec"] for case in cases]
        for i, case in enumerate(cases):
            station = Station(m, pipe, renderer, images)
            station.specs = specs
            stations[i] = station
            runners[i] = live.steps(
                station,
                cam,
                net,
                i,
                case["seed"],
                case["scene"],
                case["policy"],
                True,
                hold_ms=hold_ms,
                shifts=case["shifts"],
                details=True,
            )
            turns[i] = next(runners[i])
        while turns:
            if remote:
                packets = [session.packet(i, t, cases[i], boards[i]) for i, t in turns.items()]
                answers = session.exchange(packets, out, replay, timed=hold_ms is None)
            else:
                print("Active orders", len(turns), flush=True)
            for i, turn in list(turns.items()):
                case = cases[i]
                if remote:
                    answer = answers[f"{i:02}"]
                    boards[i] = answer["board"]
                    decision = session.decode(answer)
                else:
                    decision = predict(i, turn, case["policy"], method == "joint")
                # Jobs have separate MjData, controller, memory and progress. Restore
                # only the shared model's socket colors using an unused snapshot.
                task.data.setup(m, stations[i].shot, case["spec"])
                try:
                    turns[i] = runners[i].send(decision)
                except StopIteration as done:
                    order, log, observations = done.value
                    order.update(domain=case["spec"][0], shifts=case["shifts"])
                    orders.append(order)
                    events.extend(log)
                    ticks.extend(observations)
                    del turns[i]
    if replay is not None and next(replay, None) is not None:
        raise ValueError("Unconsumed decisions after completion")
    if method == "session":
        (out / "pending.json").unlink()
    if not remote:
        rows = []
        for i, (raw, joint) in enumerate(mappings):
            for j, color in enumerate(task.COLORS):
                rows.append({"frame": i, "color": color, "raw": raw[j], "joint": joint[j]})
        save(out / "slots.csv", rows)
    for name, rows in [("orders", orders), ("events", events), ("ticks", ticks)]:
        if rows:
            rows.sort(key=lambda t: t["frame"])
            save(out / f"{name}.csv", sim.p.vision.clean(rows))
    print(len(orders), "orders,", len(events), "decisions,", len(ticks), "VLA ticks")


def run(source, out, method, transcript=None, hold_ms=HOLD_MS):
    import torch

    cases, images = session.load(source)
    if hold_ms is None:
        if len(cases) != 1 or method not in ("session", "replay"):
            raise ValueError("Use --timed only with a single interactive order or its replay")
    elif hold_ms < 0 or hold_ms % 5:
        raise ValueError("Hold must be a non-negative multiple of 5 ms")
    if method == "replay" and transcript is None:
        raise ValueError("Please pass --transcript with the original session directory")
    replay = session.transcript(transcript) if method == "replay" else None
    out.mkdir(exist_ok=False, parents=True)
    with torch.inference_mode():
        simulate(cases, images, out, method, replay, hold_ms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "session", "smol", "joint", "replay"))
    parser.add_argument("--source", type=Path, default=Path("week19"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int, default=64)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--hold-ms", type=int, default=HOLD_MS)
    timing.add_argument("--timed", action="store_true", help="Use measured interaction delays")
    args = parser.parse_args()
    if args.mode == "prepare":
        seed = secrets.randbits(31) if args.seed is None else args.seed
        session.prepare(args.out, seed, args.count)
    else:
        run(args.source, args.out, args.mode, args.transcript, None if args.timed else args.hold_ms)
