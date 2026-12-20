"""Bootstrap whole trajectories and train five residual pose regressors on CUDA."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

import active as ac
from adapt_train import digest

STEPS = 1600
BATCH = 96


def dataset(round_id):
    rows = [row for j in range(1, round_id + 1) for row in ac.read(f"round{j}")]
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["robot"], row["round"], row["case"]), []).append(i)
    x = np.array([[float(r[k]) for k in ac.FEATURES] for r in rows])
    y = np.array([[float(r["expert_" + k]) for k in ("x", "y", "yaw")] for r in rows])
    return x, y, list(groups.values())


def train(round_id):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    x, y, groups = dataset(round_id)
    samples = []
    for member in range(ac.MEMBERS):
        rng = np.random.default_rng([12122, member])
        pool = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        samples.append(rng.choice(pool, size=(STEPS, BATCH)))
    torch.manual_seed(12123)
    order = torch.tensor(np.stack(samples, axis=1), device="cuda")
    inputs = torch.tensor(ac.inputs(x), dtype=torch.float32, device="cuda")
    targets = torch.tensor((y - ac.prior(x)) / ac.RES_SCALE, dtype=torch.float32, device="cuda")
    params = {}
    for k, (n, m) in enumerate([(inputs.size(1), 48), (48, 32), (32, 3)]):
        params[f"w{k}"] = torch.nn.Parameter(
            torch.randn(ac.MEMBERS, n, m, device="cuda") * 0.75 / n**0.5
        )
        params[f"b{k}"] = torch.nn.Parameter(torch.zeros(ac.MEMBERS, 1, m, device="cuda"))
    opt = torch.optim.AdamW(params.values(), lr=0.004)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0001)
    losses = []
    torch.cuda.synchronize()
    start = perf_counter()
    for idx in order:
        out = inputs[idx]
        for k in range(3):
            out = torch.bmm(out, params[f"w{k}"]) + params[f"b{k}"]
            if k < 2:
                out = torch.tanh(out)
        loss = torch.nn.functional.smooth_l1_loss(out, targets[idx], beta=0.2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    path = ac.OUT / f"ensemble{round_id}.npz"
    info = {
        "seconds": round(perf_counter() - start, 3),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "peak_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "members": ac.MEMBERS,
        "steps": STEPS,
        "batch": BATCH,
        "trajectories": len(groups),
        "labels": len(x),
        "base_sha256": digest(ac.BASE),
        "datasets": [digest(ac.OUT / f"round{j}.csv") for j in range(1, round_id + 1)],
        "loss_per_100": torch.stack(losses).reshape(-1, 100).mean(1).tolist(),
    }
    np.savez(path, **{k: t.detach().cpu().numpy() for k, t in params.items()})
    ac.weights.cache_clear()
    pred = ac.predict(x, round_id)
    info.update(sha256=digest(path), train_mae=np.abs(pred.mean(0) - y).mean(0).tolist())
    (ac.OUT / f"train{round_id}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=int, choices=(1, 2))
    train(parser.parse_args().round)
