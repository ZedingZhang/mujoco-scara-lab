"""Shared task-space action representation and SCARA expert chunks (week 15)."""

import csv

import numpy as np

import continuous_data as data
from continuous_sim import pose

OUT = data.p.ROOT / "week15"
METHODS = ("mlp", "act", "flow")
K = 16
DT = 0.1
SCALE = 8.0
T = np.arange(1, K + 1) / K
PROFILE = T**3 * (10 + T * (-15 + 6 * T))
BEND = 4 * np.sin(np.pi * T) ** 4
ANCHORS = data.cell.ACTIONS
SEEDS = (1511, 1512, 1513)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def inputs(goal, index):
    """One-hot VLM choice and continuous local pose, no platform ID."""
    return np.column_stack([np.eye(4)[index], (goal - ANCHORS[index]) / SCALE]).astype("f")


def nominal(index):
    return PROFILE[None, :, None] * ANCHORS[index, None, :]


def expert(goals, mode):
    a = PROFILE[None, :, None] * goals[:, None, :]
    a[:, :, 0] += mode[:, None] * BEND
    return a


def demonstrations():
    train = [r for r in data.read("labels") if r["split"] == "train"]
    assert {r["robot"] for r in train} == {"scara"}
    i = np.repeat([int(r["slot"]) for r in train], 2)
    goal = np.repeat([pose(r, "goal") for r in train], 2, axis=0)
    mode = np.tile([-1, 1], len(train))
    return inputs(goal, i), ((expert(goal, mode) - nominal(i)) / SCALE).astype("f")


def evaluation(split):
    # Multimodal conditioning is frozen. Align rows by instruction, not by the true socket.
    labels = data.read("labels")
    keep = [i for i, r in enumerate(labels) if r["split"] in split]
    rows = [labels[i] for i in keep]
    pred = {
        (int(r["frame"]), r["instruction"]): pose(r, "pred")
        for r in data.read("actions")
        if r["method"] == "hard"
    }
    with np.load(data.OUT / "features.npz") as features:
        index = features["logits"][keep].argmax(1)
    goal = np.array([pred[int(r["frame"]), r["instruction"]] for r in rows])
    return rows, inputs(goal, index), nominal(index), goal


def generate():
    OUT.mkdir(exist_ok=True)
    x, y = demonstrations()
    np.savez_compressed(OUT / "experts.npz", condition=x, residual=y)
    print(x.shape, y.shape)


if __name__ == "__main__":
    generate()
