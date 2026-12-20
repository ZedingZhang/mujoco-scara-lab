"""Evaluate grounding separately from contact success. Only the scorer sees labels."""

import argparse
import time
from collections import defaultdict

import numpy as np
import torch

import vla_cell as c
import vla_model as vm
from study import save
from vla_physics import read

METHODS = ("zero", "probe", "lora", "blind", "silent")


def score(rows):
    groups = defaultdict(list)
    for r in rows:
        for condition in (r["condition"], "all"):
            groups[r["robot"], condition, r["method"]].append(r)
    table = []
    for (robot, condition, method), group in sorted(groups.items()):
        scenes = defaultdict(list)
        for r in group:
            scenes[int(r["frame"]), int(r["template"])].append(r)
        if any(sorted(int(r["target"]) for r in v) != [0, 1, 2, 3] for v in scenes.values()):
            raise ValueError("Each frame must have four counterfactual requests per template")
        n = len(group)
        correct = sum(int(r["correct"]) for r in group)
        success = sum(int(r["success"]) for r in group)
        full = sum(all(int(r["correct"]) for r in v) for v in scenes.values())
        table.append(
            {
                "robot": robot,
                "condition": condition,
                "method": method,
                "n": n,
                "correct": correct,
                "accuracy": 100 * correct / n,
                "success": success,
                "success_pct": 100 * success / n,
                "sets": len(scenes),
                "all_four": full,
                "all_four_pct": 100 * full / len(scenes),
            }
        )
    return c.p.vision.clean(table)


@torch.no_grad()
def evaluate():
    rows = [r for r in read("labels") if r["split"] in ("layout", "stress")]
    physical = {(r["robot"], r["scene"], int(r["action"])): int(r["seated"]) for r in read("physics")}
    frames, ix = np.unique([int(r["frame"]) for r in rows], return_inverse=True)
    images = np.load(c.OUT / "images.npz")["rgb"][frames]
    processor, net = vm.load(adapter=True)
    feats = vm.encode(processor, net, images)
    tokens = vm.tokens(processor, [r["instruction"] for r in rows])
    blank = vm.encode(processor, net, [np.full_like(images[0], 128)])
    generic = vm.tokens(processor, ["Place the part in a socket."])
    vocab = vm.vocabulary(processor, net)
    params = {k: torch.from_numpy(t).cuda() for k, t in np.load(c.OUT / "probe.npz").items()}
    predictions = defaultdict(list)
    for start in range(0, len(rows), 24):
        idx = slice(start, start + 24)
        x = feats[ix[idx]]
        ids, mask = (t[idx] for t in tokens)
        with net.model.text_model.disable_adapter():
            h = vm.forward(net, x, ids, mask)
        predictions["zero"].append(h @ vocab.T)
        predictions["probe"].append((h - params["mu"]) / params["sd"] @ params["w"].T + params["b"])
        predictions["lora"].append(vm.forward(net, x, ids, mask) @ vocab.T)
        predictions["blind"].append(vm.forward(net, blank.repeat(len(x), 1, 1), ids, mask) @ vocab.T)
        predictions["silent"].append(
            vm.forward(net, x, *(t.expand(len(x), -1) for t in generic)) @ vocab.T
        )
    results = []
    for method in METHODS:
        probs = torch.cat(predictions[method]).softmax(1).cpu().numpy()
        for r, p in zip(rows, probs, strict=True):
            action = int(p.argmax())
            correct = action == int(r["target"])
            seated = physical[r["robot"], r["scene"], action]
            condition = ("stress_" if r["split"] == "stress" else "layout_") + (
                "seen" if r["template"] == "0" else "new"
            )
            results.append(
                {
                    "robot": r["robot"],
                    "scene": r["scene"],
                    "frame": r["frame"],
                    "template": r["template"],
                    "condition": condition,
                    "method": method,
                    "instruction": r["instruction"],
                    "target": int(r["target"]),
                    "action": action,
                    "confidence": float(p.max()),
                    "correct": int(correct),
                    "seated": seated,
                    "success": int(correct and seated),
                }
            )
    save(c.OUT / "predictions.csv", c.p.vision.clean(results))
    table = score(results)
    save(c.OUT / "scores.csv", table)
    for r in table:
        if r["condition"] == "all":
            print(r, flush=True)


@torch.no_grad()
def demo(frame, instruction, adapter):
    rows = [r for r in read("labels") if int(r["frame"]) == frame]
    if not rows:
        raise ValueError("Invalid frame")
    processor, net = vm.load(adapter=adapter)
    rgb = np.load(c.OUT / "images.npz")["rgb"][frame]
    tokens = vm.tokens(processor, [instruction])
    vocab = vm.vocabulary(processor, net)
    start = time.perf_counter()
    h = vm.forward(net, vm.encode(processor, net, [rgb]), *tokens)
    probs = (h @ vocab.T).softmax(1)[0].cpu().numpy()
    print("Model path, seconds", time.perf_counter() - start)
    action = int(probs.argmax())
    print(
        "Action",
        c.LETTERS[action],
        "XY and yaw offset (mm, mm, deg)",
        c.ACTIONS[action],
        "scores",
        probs,
    )
    from vla_physics import prepare

    robot = rows[0]["robot"]
    spec = list(c.scenes())[int(rows[0]["scene"])]
    m = c.model(robot)
    shot = prepare(m, robot, spec)
    print("Selected fixture only", c.execute(m, robot, shot, spec, action))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int)
    parser.add_argument("--instruction", default="Place the part in the blue socket.")
    parser.add_argument("--adapter", choices=("adapter", "contrast", "bilingual"), default="adapter")
    args = parser.parse_args()
    if args.frame is None:
        evaluate()
    else:
        demo(args.frame, args.instruction, args.adapter)
