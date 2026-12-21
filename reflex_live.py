"""Run the local policy and real week 17 planner in a single MuJoCo work order."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

import dual_rate as d
import mission as task
import reflex as r
import reflex_sim as sim
from mission_motion import Station, assignment
from study import save


def jobs():
    for i, frame in enumerate((352, 360, 398, 407)):
        for scene in ("clear", "cross", "late", "combined", "wall", "persistent"):
            yield frame, i, scene, "flex"
        yield frame, i, "wall", "strict"


def execute(station, cam, net, plan, frame, seed, scene, policy, brake):
    """Original week 18 interface. Use the measured planning delay during a hold."""
    runner = steps(station, cam, net, frame, seed, scene, policy, brake)
    request = next(runner)
    while True:
        step, order, memory, receipt = request
        text = task.prompt(order, policy, memory, receipt)
        start = perf_counter()
        memory, commands = plan(text)
        ms = (perf_counter() - start) * 1000
        print(frame, scene, policy, step, receipt, memory, commands, flush=True)
        try:
            request = runner.send((memory, commands, None, ms))
        except StopIteration as done:
            return done.value


def steps(
    station, cam, net, frame, seed, scene, policy, brake, *, hold_ms=None, shifts=0, details=False
):
    """Pause at dispatch boundaries. No physics runs while the caller obtains a decision.

    Send (new memory, plan, optional explicit slot, measured milliseconds). A fixed
    simulated hold allows paired comparisons with an interactive planner. For compound
    tests, move the board after the last observation on the second job's first
    `shifts` placement attempts, using the same fault as week 17.
    """
    order = task.ORDERS[20 + seed % 4]
    station.reset(frame)
    key = {"frame": frame, "seed": seed, "scene": scene, "policy": policy, "brake": int(brake)}
    memory, receipt = task.INITIAL, task.START
    completed, log, ticks = [], [], []
    failures = Counter()
    pending = None
    requested = None
    injected = False
    status = "limit"
    for step in range(8):
        memory, commands, slot, ms = yield step, order, memory, receipt
        action = commands[0]
        row = dict(
            **key,
            step=step,
            job=receipt[0],
            event=receipt[1],
            memory=memory,
            plan=" ".join(commands),
            ms=ms,
            action=action,
            skill="",
            transfer="",
            feedback="",
            slot=None,
            truth=None,
            outcome="",
            within=None,
            grip_z_mm=None,
            hold_ms=None,
        )
        log.append(row)
        if details:
            row.update(shifted=0, xy_mm=None, yaw_deg=None)
        if pending is not None:
            count = int(np.ceil((ms if hold_ms is None else hold_ms) / 5))
            sim.mj.mj_step(station.m, pending.d, nstep=20 * count)
            row.update(hold_ms=count * 5, grip_z_mm=pending.d.qpos[8] * 1000)
        if action == "stop":
            status = "stop" if any(n == 2 for n in failures.values()) else "early_stop"
            break
        if any(n >= 2 for n in failures.values()):
            status = "exhausted"
            break
        if action == "end":
            status = "complete" if len(completed) == 3 else "early_end"
            break
        if action == "wait" and requested == "ask_busy":
            # One wait period releases the temporary gate in strict-order trials.
            sim.mj.mj_step(station.m, pending.d, nstep=2000)
            pending.cleared = True
            row["feedback"] = "wait"
            receipt = ("", "wait")
            continue
        if action not in order or action in completed:
            status = "invalid"
            break
        # The task template assigns an approach side, independent of obstacle motion.
        skill = 1 + (order.index(action) + seed) % 2
        row["skill"] = r.SKILLS[skill]
        if pending is None:
            trigger = action == order[1] and not injected
            injected |= trigger
            challenge = "cross" if scene == "late" else scene
            transfer = sim.Transfer(
                station.m,
                cam,
                net,
                challenge if trigger else "clear",
                seed,
                skill,
                spec=station.spec,
            )
            if trigger and scene == "late":
                transfer.cfg["onset"] = 12
            result = transfer.grasp()
        else:
            transfer = pending
            transfer.skill = skill
            if requested == "ask_busy":
                # The environment reopens only after a wait or a changed destination.
                if action != order[1]:
                    transfer.cleared = True
                result = "carry"
            else:
                result = transfer.grasp(resume=True)
            pending = None
            requested = None
        if result == "carry":
            result = transfer.carry(brake=brake)
        row["transfer"] = result
        ticks.extend(dict(**key, step=step, **t) for t in transfer.log)
        transfer.log.clear()
        if result in ("ask_busy", "ask_reject"):
            pending, requested = transfer, result
            feedback = "busy" if result == "ask_busy" else "reject"
        elif result == "arrived":
            # Reuse exactly the carried object and arm state for final placement.
            transfer.d.mocap_pos[4:] = [0, 0, -0.3]
            if slot is None:
                slot = (
                    assignment(station.scores())[task.COLORS.index(action)]
                    if memory[order.index(action)] == "F"
                    else station.ground(action)
                )
            late = action == order[1] and failures[action] < shifts
            truth = station.layout.index(action)
            path = d.plan(station.pipe, station.reference, slot)
            trial, _ = d.rollout(
                station.m,
                transfer.d,
                station.renderer,
                station.spec,
                station.pipe,
                station.reference,
                [slot],
                [path],
                station.goals[slot],
                d.displacement(station.goals) if late else d.p.ZERO,
                "static",
                "dual",
                recovery=True,
                late_shift=late,
            )
            if details:
                row.update(shifted=int(late), xy_mm=trial["xy_mm"], yaw_deg=trial["yaw_deg"])
            row.update(slot=slot, truth=truth, outcome=trial["outcome"], within=trial["within"])
            ok = slot == truth and trial["outcome"] == "ok" and trial["within"]
            feedback = "ok" if ok else "reject"
            if ok:
                completed.append(action)
        else:
            status = result
            break
        row["feedback"] = feedback
        receipt = (action, feedback)
        failures[action] += int(feedback == "reject")
    expected = (order[0], order[2], order[1]) if scene == "wall" and policy == "flex" else order
    return (
        dict(
            **key,
            order=" ".join(order),
            completed=" ".join(completed),
            status=status,
            success=int(status == "complete" and tuple(completed) == expected),
            requests=sum(x["transfer"].startswith("ask") for x in log),
            retries=sum(t["choice"] == "retry" for t in ticks),
        ),
        log,
        ticks,
    )


def run(out, selected, brake):
    import torch

    import vla_model as vm
    from chunk_live import Pipeline
    from mission_model import Planner

    torch.set_num_threads(1)
    images = np.load(task.data.OUT / "images.npz")["rgb"]
    processor, base = vm.load(adapter=str(task.OUT / "planner"))
    planner = Planner(processor, base)
    pipe = Pipeline()
    net = r.load()
    m = sim.model()
    results, decisions, observations = [], [], []
    with (
        torch.inference_mode(),
        sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as cam,
        sim.mj.Renderer(m, 320, 320) as board,
    ):
        station = Station(m, pipe, board, images)
        for frame, seed, scene, policy in selected:
            feature = vm.encode(processor, base, images[frame : frame + 1])
            torch.cuda.synchronize()

            def predict(text, feature=feature):
                return planner.predict(feature, [text])[0]

            result, log, ticks = execute(
                station, cam, net, predict, frame, seed, scene, policy, brake
            )
            print(result, flush=True)
            results.append(result)
            decisions.extend(log)
            observations.extend(ticks)
    if out:
        out.mkdir(exist_ok=True, parents=True)
        for name, rows in [
            ("orders", results),
            ("events", decisions),
            ("live_ticks", observations),
        ]:
            save(out / f"{name}.csv", sim.p.vision.clean(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=(*sim.SCENES, "late", "all"), default="wall")
    parser.add_argument("--policy", choices=task.POLICIES, default="flex")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--brake", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    run(
        args.out, jobs() if args.scene == "all" else [(352, 0, args.scene, args.policy)], args.brake
    )
