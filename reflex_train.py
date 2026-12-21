"""Supervise a local skill policy with randomized sensor-space demonstrations."""

import numpy as np
import torch
from torch.nn.functional import cross_entropy

import reflex as r
from study import save


def examples(seed, n):
    rng = np.random.default_rng(seed)
    skill = rng.choice(3, n, p=[0.24, 0.38, 0.38])
    attempt = rng.integers(0, 2, n)
    x = rng.uniform(-116, 115, n)
    x[skill == 0] = -115
    y = rng.uniform(-45, 45, n)
    z = rng.normal(0, 0.2, n)
    jaw = np.where((skill == 0) & (rng.random(n) < 0.55), -1.5, 1.5) + rng.normal(0, 0.15, n)
    kind = rng.choice(5, n, p=[0.2, 0.17, 0.22, 0.25, 0.16])
    # No post, centered, offset, moving, full-width blockage.
    pos = rng.uniform(-55, 55, n)
    pos[kind == 1] *= 0.055
    pos[kind == 2] = rng.choice([-1, 1], n)[kind == 2] * rng.uniform(9, 28, (kind == 2).sum())
    pos[kind == 4] *= 0.15
    width = np.where(kind == 4, rng.uniform(110, 164, n), rng.uniform(19, 29, n))
    pos[kind == 0] = width[kind == 0] = 0
    speed = np.where(kind == 3, rng.choice([-1, 1], n) * rng.uniform(5, 12, n), 0)
    old = pos - speed
    old_width = width.copy()
    missing = (rng.random(n) < 0.1) | (kind == 0)
    old[missing] = old_width[missing] = 0
    speed[missing] = 0
    # Predict which side stays clear when a crossing post reaches the center.
    side = np.where(speed != 0, speed < 0, np.where(abs(pos) < 6, skill == 1, pos < 0))
    action = np.where(side, 1, 2)
    action[kind == 0] = 0
    action[kind == 4] = 5
    action[(x >= -33) & (x < 36)] = 3
    action[x >= 36] = 0
    grasp = np.where(jaw > 0, 0, np.where(attempt == 0, 4, 6))
    action = np.where(skill == 0, grasp, action)
    sensors = np.column_stack(
        [old, old_width, speed, pos, width, np.zeros(n), x, y, z, jaw, attempt]
    )
    return (
        torch.from_numpy(sensors.astype("f") / r.SCALE),
        torch.from_numpy(skill),
        torch.from_numpy(action),
    )


def main():
    torch.manual_seed(1801)
    torch.set_num_threads(2)
    r.OUT.mkdir(exist_ok=True)
    net = r.network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    x, s, y = examples(1802, 49152)
    vx, vs, vy = examples(1803, 8192)
    history = []
    best = float("inf")
    for epoch in range(1, 31):
        for j in torch.randperm(len(y)).split(512):
            loss = cross_entropy(net(x[j], s[j]), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = net(vx, vs)
            val = cross_entropy(logits, vy).item()
            acc = (logits.argmax(1) == vy).float().mean().item()
        if val < best:
            best = val
            np.savez(r.OUT / "policy.npz", **{k: v.numpy() for k, v in net.state_dict().items()})
        history.append({"epoch": epoch, "val_loss": val, "val_accuracy": acc})
    save(r.OUT / "training.csv", history)
    print(min(history, key=lambda row: row["val_loss"]))


if __name__ == "__main__":
    main()
