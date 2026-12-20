"""Offline seed sensitivity and conditional diversity, independent of physical scoring."""

import numpy as np
import torch

import chunk_data as c
from chunk_model import model
from chunk_predict import noise
from chunk_train import arrays, train
from study import save


@torch.inference_mode()
def audit(name, net, seed):
    rows, x, base, goal = c.evaluation(("test", "shift"))
    x = torch.from_numpy(x).cuda()
    n = len(rows) // 2
    path = base + c.SCALE * net(x, noise(n).repeat(2, 1, 1) if name == "flow" else None).cpu().numpy()
    output = []
    samples = []
    for arm in c.data.p.ROBOTS:
        idx = np.array([r["robot"] == arm for r in rows])
        err = path[idx, -1] - goal[idx]
        mm = np.linalg.norm(err[:, :2], axis=1)
        yaw = abs(err[:, 2])
        output.append(
            {
                "method": name,
                "seed": seed,
                "robot": arm,
                "n": idx.sum(),
                "xy_mm": mm.mean(),
                "yaw_deg": yaw.mean(),
                "p95_xy": np.quantile(mm, 0.95),
                "p95_yaw": np.quantile(yaw, 0.95),
            }
        )
    # 32 draws per condition; ACT prior samples are diagnostic only.
    draws = 32
    x = x.repeat_interleave(draws, dim=0)
    rng = torch.Generator(device="cuda").manual_seed(1516)
    z = None
    if name == "flow":
        z = torch.randn(len(x), c.K, 3, device="cuda", generator=rng)
    elif name == "act":
        z = torch.randn(len(x), 8, device="cuda", generator=rng)
    out = torch.cat(
        [net(x[i : i + 512], None if z is None else z[i : i + 512]) for i in range(0, len(x), 512)]
    )
    delta = (
        out.cpu().numpy().reshape(len(rows), draws, c.K, 3) * c.SCALE
        + base[:, None]
        - goal[:, None, None, :] * c.PROFILE[None, None, :, None]
    )
    bend = delta[:, :, 7, 0]
    left = abs(bend + 4) <= 1
    right = abs(bend - 4) <= 1
    for j, r in enumerate(rows):
        samples.append(
            {
                "method": name,
                "seed": seed,
                "robot": r["robot"],
                "frame": r["frame"],
                "slot": r["slot"],
                "draws": draws,
                "left": left[j].sum(),
                "right": right[j].sum(),
                "both": int(left[j].any() and right[j].any()),
                "center": int((abs(bend[j]) < 1).sum()),
                "std_mm": bend[j].std(),
                "mean_abs_mode_error_mm": abs(abs(bend[j]) - 4).mean(),
            }
        )
    return output, samples


def main():
    data = arrays()
    history, info, metrics, modes = [], [], [], []
    for seed in c.SEEDS:
        for name in c.METHODS:
            if seed == c.SEEDS[0]:
                net = model(name, weights=True)
            else:
                net, h, i = train(name, seed, *data)
                history.extend(h)
                info.append(i)
            a, b = audit(name, net, seed)
            metrics.extend(a)
            modes.extend(b)
            del net
    for name, rows in [
        ("seeds", metrics),
        ("modes", modes),
        ("extra_training", history),
        ("extra_runtime", info),
    ]:
        save(c.OUT / (name + ".csv"), c.data.p.vision.clean(rows))


if __name__ == "__main__":
    main()
