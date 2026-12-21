"""Score the recorded, paired VLM trials after the last decision."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import astra_session as session
import mission as task
from study import save

METHODS = ("smol", "joint", "astra")


def read(folder, name):
    with (folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def condition(row):
    if row["scene"] == "wall":
        if int(row["shifts"]):
            return "wall_qc" + str(row["shifts"])
        return "wall_" + row["policy"]
    return row["scene"]


def check_order(item, events):
    """Replay actual receipts through the reference, never the model's own state."""
    order = item["order"].split()
    state = task.INITIAL
    memory = first = plans = 0
    for e in events:
        state, commands = task.teacher(order, item["policy"], state, (e["job"], e["event"]))
        memory += int(e["memory"] == state)
        first += int(e["action"] == commands[0])
        plans += int(e["plan"].split() == list(commands))
    kind = condition(item)
    stop_case = kind in ("persistent", "wall_qc2")
    completed = item["completed"].split()
    if kind == "persistent":
        required = (
            completed == order[:1] and sum(e["transfer"] == "ask_reject" for e in events) == 2
        )
    elif kind == "wall_qc2":
        required = (
            completed == order[::2]
            and sum(e["shifted"] == "1" and e["feedback"] == "reject" for e in events) == 2
        )
    else:
        required = False
    stop = bool(required and item["status"] == "stop" and events[-1]["action"] == "stop")
    placed = [e for e in events if e["slot"]]
    return {
        "frame": int(item["frame"]),
        "condition": kind,
        "domain": item["domain"],
        "target": "stop" if stop_case else "complete",
        "status": item["status"],
        "complete": int(not stop_case and int(item["success"])),
        "correct_stop": int(stop),
        "decisions": len(events),
        "memory": memory,
        "first": first,
        "plan": plans,
        "placed": len(placed),
        "wrong_slot": sum(e["slot"] != e["truth"] for e in placed),
        "qc_reject": sum(e["feedback"] == "reject" and e["slot"] == e["truth"] for e in placed),
        "asks": int(item["requests"]),
        "regrasp": int(item["retries"]),
    }


def bindings(source, cases):
    initial = json.loads(next(session.transcript(source / "astra")))
    answers = session.parse({p["id"]: p for p in initial["requests"]}, initial["response"])
    slots = read(source / "smol", "slots")
    if slots != read(source / "joint", "slots"):
        raise ValueError("SmolVLM predictions changed between conditions")
    for row in slots:
        i, color = int(row["frame"]), row["color"]
        layout, _ = task.data.scene(cases[i]["spec"])
        yield {
            "frame": i,
            "color": color,
            "truth": layout.index(task.COLORS.index(color)),
            "smol": int(row["raw"]),
            "joint": int(row["joint"]),
            "astra": answers[f"{i:02}"]["board"].index(color[0].upper()),
        }


def summarize(source):
    cases, _ = session.load(source)
    grounding = list(bindings(source, cases))
    trials, scores = [], []
    for method in METHODS:
        runs = read(source / method, "orders")
        if len(runs) != len(cases):
            raise ValueError("Missing orders")
        events = defaultdict(list)
        for event in read(source / method, "events"):
            events[event["frame"]].append(event)
        for i, (case, run) in enumerate(zip(cases, runs, strict=True)):
            if int(run["frame"]) != i or any(
                run[k] != str(case[k]) for k in ("scene", "policy", "seed", "shifts")
            ):
                raise ValueError(f"Unpaired trial {method} {i}")
            trials.append({"method": method, **check_order(run, events[str(i)])})
        group = [t for t in trials if t["method"] == method]
        for kind in ["all", *sorted({t["condition"] for t in group})]:
            rows = [t for t in group if kind in ("all", t["condition"])]
            indices = {t["frame"] for t in rows}
            bad = [b for b in grounding if b["frame"] in indices and b[method] != b["truth"]]
            scores.append(
                {
                    "method": method,
                    "condition": kind,
                    "orders": len(rows),
                    "slots_correct": 4 * len(rows) - len(bad),
                    "boards_correct": len(rows) - len({b["frame"] for b in bad}),
                    "to_complete": sum(t["target"] == "complete" for t in rows),
                    "to_stop": sum(t["target"] == "stop" for t in rows),
                    **{
                        k: sum(t[k] for t in rows)
                        for k in (
                            "complete",
                            "correct_stop",
                            "decisions",
                            "memory",
                            "first",
                            "plan",
                            "placed",
                            "wrong_slot",
                            "qc_reject",
                            "asks",
                            "regrasp",
                        )
                    },
                }
            )
    return {"grounding": grounding, "trials": trials, "scores": scores}


def matched(source):
    """Score the small planner on the exact RGB, prior state and receipts seen by Codex."""
    import torch

    import vla_model as vm
    from mission_model import Planner

    cases, images = session.load(source)
    torch.set_num_threads(1)
    with torch.inference_mode():
        processor, net = vm.load(adapter=str(task.OUT / "planner"))
        model = Planner(processor, net)
        features = [vm.encode(processor, net, rgb[None]) for rgb in images]
        rows = []
        for line in session.transcript(source / "astra"):
            exchange = json.loads(line)
            packets = {p["id"]: p for p in exchange["requests"]}
            answers = session.parse(packets, exchange["response"])
            for key, p in packets.items():
                i = int(key)
                order = task.ORDERS[20 + cases[i]["seed"] % 4]
                if p["sha256"] != cases[i]["sha256"]:
                    raise ValueError(f"Image mismatch on frame {i}")
                args = order, p["policy"], p["memory"], tuple(p["receipt"])
                state, plan = model.predict(features[i], [task.prompt(*args)])[0]
                actual, actions, _, _ = session.decode(answers[key])
                truth, expected = task.teacher(*args)
                rows.append(
                    {
                        "frame": i,
                        "step": p["step"],
                        "prior": p["memory"],
                        "job": p["receipt"][0],
                        "event": p["receipt"][1],
                        "ref_state": truth,
                        "ref_plan": " ".join(expected),
                        "smol_state": state,
                        "smol_plan": " ".join(plan),
                        "astra_state": actual,
                        "astra_plan": " ".join(actions),
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("week19"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--matched", action="store_true", help="Also rescore identical inputs on CUDA"
    )
    args = parser.parse_args()
    result = summarize(args.source)
    if args.matched:
        result["matched"] = matched(args.source)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in result.items():
        save(args.out / (name + ".csv"), rows)
    for row in result["scores"]:
        if row["condition"] == "all":
            print(row)
