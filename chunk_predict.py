"""Predict a chunk per request. No best-of-N sampling or access to test poses."""

import numpy as np
import torch

import chunk_data as c
from chunk_model import model
from study import save


def smooth(actions):
    # Symmetric five-point filter on the residual sequence, preserve both boundaries.
    a = torch.cat([torch.zeros_like(actions[:, :1]), actions], dim=1)
    ext = torch.cat([-a[:, 1:3].flip(1), a, 2 * a[:, -1:] - a[:, -3:-1].flip(1)], dim=1)
    b = sum(w * ext[:, i : i + c.K + 1] for i, w in enumerate([1, 4, 6, 4, 1])) / 16
    return torch.cat([b[:, 1:-1], actions[:, -1:]], dim=1)


def noise(n, device="cuda"):
    return torch.randn(
        (n, c.K, 3), device=device, generator=torch.Generator(device=device).manual_seed(1515)
    )


@torch.inference_mode()
def main():
    rows, x, base, goal = c.evaluation(("test", "shift"))
    n = len(rows) // 2
    assert all(
        (a["scene"], a["instruction"]) == (b["scene"], b["instruction"])
        for a, b in zip(rows[:n], rows[n:], strict=True)
    )
    z = noise(n).repeat(2, 1, 1)
    x = torch.from_numpy(x).cuda()
    nets = {k: model(k, weights=True) for k in c.METHODS}
    out = {k: net(x, z if k == "flow" else None) for k, net in nets.items()}
    out["flow2"] = nets["flow"](x, z, steps=2)
    out["filtered"] = smooth(out["flow"])
    paths = []
    index = []
    for name, res in out.items():
        path = base + c.SCALE * res.cpu().numpy()
        assert np.isfinite(path).all()
        err = path[:, -1] - goal
        print(name, "mean tracking XY", np.linalg.norm(err[:, :2], axis=1).mean())
        for j, r in enumerate(rows):
            index.append(
                dict(
                    id=len(index),
                    method=name,
                    **{k: r[k] for k in ("robot", "frame", "scene", "split", "slot", "instruction")},
                    choice=int(x[j, :4].argmax()),
                    track_mm=np.linalg.norm(err[j, :2]),
                    track_deg=abs(err[j, 2]),
                )
            )
        paths.append(path)
    np.savez_compressed(c.OUT / "plans.npz", path=np.concatenate(paths), noise=z[:n].cpu().numpy())
    save(c.OUT / "index.csv", c.data.p.vision.clean(index))


if __name__ == "__main__":
    main()
