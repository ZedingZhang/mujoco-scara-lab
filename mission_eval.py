"""Closed-loop work orders using VLM-generated plans, receipt memory and matched VLA trials."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import mission as task
from study import save

METHODS = ("vlm", "no_memory", "fixed", "no_reaction", "rules", "oracle", "recheck")
LIMIT = 8


def read(name, root=task.OUT):
    with (root / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class Replay:
    def __init__(self, root):
        self.bindings = {(int(r["frame"]), r["color"]): r for r in read("grounding", root)}
        self.trials = {
            (int(r["frame"]), int(r["slot"]), r["scenario"]): r for r in read("motion", root)
        }

    def __call__(self, frame, color, scenario, binding):
        pair = self.bindings[frame, color]
        slot = int(pair[binding])
        return slot, int(pair["truth"]), self.trials[frame, slot, scenario]


def episode(frame, order, affected, policy, fault, method, dispatch):
    """Yield only the board ID and text. The evaluator never supplies a correct plan to a VLM."""
    key = {
        "frame": frame,
        "order": " ".join(order),
        "affected": order[affected],
        "policy": policy,
        "fault": fault,
        "method": method,
    }
    log, accepted, remaining = [], [], ()
    memory, receipt, expected_memory = task.INITIAL, task.START, task.INITIAL
    injected = False
    rejected = Counter()
    blocked = None
    status = "limit"
    for step in range(LIMIT):
        prior = task.INITIAL if method == "no_memory" else memory
        if method in ("rules", "oracle"):
            memory, plan = task.teacher(order, policy, prior, receipt)
        elif method == "fixed" and step:
            plan = remaining
        else:
            memory, plan = yield frame, task.prompt(order, policy, prior, receipt)
        expected_memory, expected = task.teacher(order, policy, expected_memory, receipt)
        action = plan[0] if plan else "invalid"
        remaining = plan[1:]
        row = dict(
            **key,
            step=step,
            prior=prior,
            job=receipt[0],
            event=receipt[1],
            memory=memory,
            expected_memory=expected_memory,
            plan=" ".join(plan),
            expected_plan=" ".join(expected),
            action=action,
            correct=int(action == expected[0]),
            slot=None,
            truth=None,
            binding="",
            scenario="",
            outcome="",
            within=None,
            feedback="",
        )
        log.append(row)
        if action != "stop" and any(n >= 2 for n in rejected.values()):
            status = "exhausted"
            break
        if action in ("end", "stop"):
            status = action
            break
        if action == "wait":
            blocked = None
            receipt = ("", "wait")
        elif action not in order or action in accepted:
            status = "duplicate" if action in accepted else "invalid"
            break
        elif action == blocked or (action == order[affected] and fault == "busy" and not injected):
            blocked, injected = action, True
            receipt = (action, "busy")
        else:
            late = action == order[affected] and (
                fault == "persistent" or (fault == "reject" and not injected)
            )
            injected |= late
            scenario = "late" if late else "open" if method == "no_reaction" else "move"
            binding = "truth" if method == "oracle" else "slot"
            if method == "recheck" and memory[order.index(action)] == "F":
                binding = "joint"
            slot, truth, trial = dispatch(frame, action, scenario, binding)
            ok = slot == truth and trial["outcome"] == "ok" and int(trial["within"]) == 1
            row.update(
                slot=slot,
                truth=truth,
                binding=binding,
                scenario=scenario,
                outcome=trial["outcome"],
                within=int(trial["within"]),
            )
            receipt = (action, "ok" if ok else "reject")
            if ok:
                accepted.append(action)
            else:
                rejected[action] += 1
            blocked = None
        row["feedback"] = receipt[1]
    complete = status == "end" and len(accepted) == len(order)
    ordered = all(r["correct"] for r in log)
    success = complete and ordered
    proper_stop = status == "stop" and ordered and expected == ("stop",)
    return dict(
        **key,
        status=status,
        steps=len(log),
        completed=" ".join(accepted),
        injected=int(injected),
        accepted=len(accepted),
        complete=int(complete),
        success=int(success),
        proper_stop=int(proper_stop),
        wrong_slot=sum(r["slot"] != r["truth"] for r in log),
        attempts=sum(r["slot"] is not None for r in log),
        protocol=int(success or proper_stop),
    ), log


def play(jobs, planner):
    """Batch independent episodes by decision round, never following a teacher continuation."""
    active, results = [], []
    for job in jobs:
        try:
            active.append((job, next(job)))
        except StopIteration as done:
            results.append(done.value)
    while active:
        planner.fill(q for _, q in active)
        pending = []
        for job, query in active:
            try:
                pending.append((job, job.send(planner(*query))))
            except StopIteration as done:
                results.append(done.value)
        active = pending
    return sorted(
        results, key=lambda item: tuple(item[0][k] for k in ("frame", "policy", "fault", "method"))
    )


def summarize(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r["method"], r["fault"]].append(r)
    for (method, fault), rows in sorted(groups.items()):
        totals = {
            key: sum(int(r[key]) for r in rows)
            for key in (
                "injected",
                "complete",
                "success",
                "proper_stop",
                "protocol",
                "wrong_slot",
                "attempts",
            )
        }
        yield dict(
            method=method,
            fault=fault,
            n=len(rows),
            **totals,
            duplicates=sum(r["status"] == "duplicate" for r in rows),
            mean_steps=sum(int(r["steps"]) for r in rows) / len(rows),
        )


def main(root):
    from mission_model import Inference

    cases = list(task.cases())
    planner = Inference([f for f, _, _ in cases], np.load(task.data.OUT / "images.npz")["rgb"])
    trials = Replay(root)
    results = play(
        (
            episode(frame, order, affected, policy, fault, method, trials)
            for frame, order, affected in cases
            for policy in task.POLICIES
            for fault in task.FAULTS
            for method in METHODS
            if method != "no_reaction" or fault == "clean"
        ),
        planner,
    )
    runs = [r for r, _ in results]
    save(root / "orders.csv", runs)
    save(root / "events.csv", [event for _, log in results for event in log])
    save(root / "scores.csv", list(summarize(runs)))
    print(len(runs), "orders", len(planner.cache), "unique VLM prompts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=task.OUT)
    main(parser.parse_args().out)
