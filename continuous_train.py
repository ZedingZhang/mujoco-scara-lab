"""Train direct and spatial policies on SCARA only. Use a held-out layout group for selection."""

import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import continuous_data as d
from continuous_model import Policy, crops, jaw_states
from study import save

STEPS = 1500
SEED = 1413
BATCH = 16


def arrays(device):
    rows = d.read("labels")
    y = np.array([[float(r["goal_" + k]) for k in ("x", "y", "yaw")] for r in rows])
    slots = np.array([int(r["slot"]) for r in rows]).reshape(-1, 4)
    goals = y.reshape(-1, 4, 3)
    dense = np.take_along_axis(goals, slots.argsort(1)[..., None], axis=1)
    f = np.load(d.OUT / "features.npz")
    h = f["hidden"].reshape(-1, 4, 576)
    logits = f["logits"].reshape(-1, 4, 4)
    images = np.load(d.OUT / "images.npz")["rgb"]
    x = torch.cat([crops(torch.from_numpy(a).to(device)) for a in np.array_split(images, 12)])
    train, val = [
        torch.tensor([i for i, r in enumerate(rows[::4]) if r["split"] == s], device=device)
        for s in ("train", "val")
    ]
    return (
        train,
        val,
        x,
        *(torch.tensor(a, dtype=torch.float32, device=device) for a in (h, logits, goals, dense)),
    )


def main():
    torch.manual_seed(SEED)
    train, val, x, h, logits, goals, dense = arrays("cuda")
    net = Policy().cuda()
    net.mu.copy_(h[train].mean((0, 1)))
    net.sd.copy_(h[train].std((0, 1)).clamp_min(0.001))
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00004)
    best = float("inf")
    history = []
    begin = perf_counter()
    for step in range(1, STEPS + 1):
        net.train()
        idx = train[torch.randint(len(train), (BATCH,), device="cuda")]
        patch = x[idx]
        patch = patch * (
            0.92 + 0.16 * torch.rand(BATCH, 1, 1, 1, 1, device="cuda")
        ) + 0.012 * torch.randn_like(patch)
        direct, spatial, points, _ = net.predict(h[idx], logits[idx], patch)
        err, high, labels = jaw_states(256, "cuda")
        grip = F.binary_cross_entropy_with_logits(net.opening(err, high), labels)

        def loss(a, b, scale):
            return F.smooth_l1_loss((a - b) / scale, torch.zeros_like(a), beta=0.06)

        total = (
            loss(direct, goals[idx], net.scale)
            + loss(spatial, goals[idx], net.local)
            + loss(points, dense[idx], net.local)
            + grip
        )
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                a, b, pts, _ = net.predict(h[val], logits[val], x[val])
                metrics = {}
                for name, delta in (
                    ("direct", a - goals[val]),
                    ("spatial", b - goals[val]),
                    ("local", pts - dense[val]),
                ):
                    metrics[name + "_xy"] = delta[..., :2].norm(dim=-1).mean().item()
                    metrics[name + "_yaw"] = delta[..., 2].abs().mean().item()
                score = metrics["spatial_xy"] + metrics["spatial_yaw"]
                if score < best:
                    best = score
                    selected = step
                    np.savez(
                        d.OUT / "policy.npz",
                        **{k: t.cpu().numpy() for k, t in net.state_dict().items()},
                    )
                history.append(dict(step=step, **metrics))
                print(history[-1], flush=True)
    info = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "seed": SEED,
        "train_frames": len(train),
        "val_frames": len(val),
        "steps": STEPS,
        "selected": selected,
        "batch": BATCH,
        "seconds": round(perf_counter() - begin, 3),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "parameters": sum(p.numel() for p in net.parameters()),
    }
    save(d.OUT / "training.csv", history)
    (d.OUT / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
