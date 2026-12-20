"""Fixed-budget single GPU training. Select only on SCARA validation goal tracking."""

import time

import numpy as np
import torch

import chunk_data as d
from chunk_model import model
from study import save

BATCH = 128
STEPS = {"mlp": 4000, "act": 4000, "flow": 16000}


def train(name, seed, x, y, val):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = model(name)
    steps = STEPS[name]
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006 if name == "act" else 0.002, fused=True)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000015)
    rng = torch.Generator(device="cuda").manual_seed(1500)
    noise = torch.randn((len(val), d.K, 3), device="cuda", generator=rng) if name == "flow" else None
    torch.cuda.synchronize()
    start = time.perf_counter()
    best = float("inf")
    history = []
    for step in range(1, steps + 1):
        idx = torch.randint(len(x), (BATCH,), device="cuda")
        net.train()
        loss = net.loss(x[idx], y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        anneal.step()
        if step % (steps // 10):
            continue
        net.eval()
        with torch.inference_mode():
            out = net(val, noise)
            delta = (out[:, -1] - val[:, 4:]) * d.SCALE
            xy = delta[:, :2].norm(dim=-1).mean().item()
            yaw = delta[:, 2].abs().mean().item()
            record = {
                "method": name,
                "seed": seed,
                "step": step,
                "loss": loss.item(),
                "val_xy": xy,
                "val_yaw": yaw,
            }
            history.append(record)
            print(record, flush=True)
            if xy + yaw < best:
                best = xy + yaw
                chosen = step
                state = {k: t.cpu().numpy().copy() for k, t in net.state_dict().items()}
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if seed == d.SEEDS[0]:
        np.savez_compressed(d.OUT / (name + ".npz"), **state)
    net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    meta = {
        "method": name,
        "seed": seed,
        "steps": steps,
        "batch": BATCH,
        "selected": chosen,
        "seconds": round(seconds, 3),
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "parameters": sum(p.numel() for p in net.parameters()),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    print(meta, flush=True)
    return net, history, meta


def arrays():
    with np.load(d.OUT / "experts.npz") as f:
        x, y = [torch.from_numpy(f[k]).cuda() for k in ("condition", "residual")]
    records = [r for r in d.data.read("labels") if r["split"] == "val"]
    val = torch.from_numpy(
        d.inputs(
            np.array([d.pose(r, "goal") for r in records]),
            np.array([int(r["slot"]) for r in records]),
        )
    ).cuda()
    return x, y, val


def main():
    x, y, val = arrays()
    hist, meta = [], []
    seed = d.SEEDS[0]
    for name in d.METHODS:
        net, log, info = train(name, seed, x, y, val)
        hist.extend(log)
        meta.append(info)
        save(d.OUT / "training.csv", hist)
        save(d.OUT / "runtime.csv", meta)
        del net


if __name__ == "__main__":
    main()
