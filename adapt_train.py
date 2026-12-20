"""Fixed-update supervised adaptation of the week-10 RGB model on CUDA."""

import hashlib
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

import adapt_data as ad
import pose_train as source
from study import save

STEPS = 240
BATCH = 64
LR = 0.0003


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subset(seed, budget):
    if seed not in ad.POOLS or budget not in ad.BUDGETS:
        raise ValueError((seed, budget))
    start = ad.POOLS.index(seed) * ad.COUNT * 2
    return slice(start, start + 2 * budget)


def target_data(device):
    with np.load(ad.OUT / "so101.npz", allow_pickle=False) as f:
        x = f["rgb"]
    rows = ad.read("labels")
    if len(x) != 2 * ad.COUNT * len(ad.POOLS) or len(rows) != len(x):
        raise ValueError("Incomplete SO-101 dataset")
    for i, row in enumerate(rows):
        pool, idx = divmod(i // 2, ad.COUNT)
        if tuple(int(row[k]) for k in ("frame", "pool", "index", "stage")) != (
            i,
            ad.POOLS[pool],
            idx,
            i % 2,
        ):
            raise ValueError(f"Invalid target sample {i}")
    y = torch.tensor(
        [[float(r["label_" + k]) for k in ("x", "y", "yaw")] for r in rows], device=device
    )
    return torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255.0, y / y.new_tensor(
        source.SCALE
    )


def path(method, budget, seed):
    if method == "zero":
        return ad.BASE
    return ad.OUT / "weights" / (ad.key(method, budget, seed) + ".npz")


def network(method, budget, seed):
    net = source.PoseCNN()
    with np.load(path(method, budget, seed), allow_pickle=False) as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


def training_mode(net, method):
    net.train()
    if method == "frozen":
        net.encoder.requires_grad_(False)
        net.encoder.eval()  # Includes BatchNorm running means, variances and counters.


@torch.inference_mode()
def metrics(net, x, y):
    net.eval()
    errors = (net(x) - y) * y.new_tensor(source.SCALE)
    return errors[:, :2].norm(dim=1).mean().item(), errors[:, 2].abs().mean().item()


def fit(method, budget, seed, src, tgt):
    sx, sy, vx, vy = src
    sel = subset(seed, budget)
    tx, ty = (t[sel] for t in tgt)
    net = network("zero", 0, 0).cuda().to(memory_format=torch.channels_last)
    training_mode(net, method)
    frozen = {k: t.clone() for k, t in net.encoder.state_dict().items()} if method == "frozen" else {}
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR / 20)
    # Identical target frames and target augmentation across all three methods.
    torch.manual_seed(seed + 100)
    order = torch.Generator(device="cuda").manual_seed(seed + 200)
    it = torch.randint(len(tx), (STEPS, BATCH), device="cuda", generator=order)
    ix = torch.randint(len(sx), (STEPS, BATCH), device="cuda", generator=order)
    history = []
    losses = []
    start = perf_counter()
    for step in range(STEPS):
        a, b = source.augment(tx[it[step]], ty[it[step]])
        # Consume the same RNG sequence even when the source batch is unused.
        c, d = source.augment(sx[ix[step]], sy[ix[step]])
        if method == "joint":
            a, b = torch.cat((a, c)), torch.cat((b, d))
        opt.zero_grad(set_to_none=True)
        pred = net(a.contiguous(memory_format=torch.channels_last))
        objective = F.smooth_l1_loss(pred, b, beta=0.1)
        objective.backward()
        opt.step()
        lr.step()
        losses.append(objective.detach())
        if (step + 1) % 40 == 0:
            train_xy, train_yaw = metrics(net, tx, ty)
            dev_xy, dev_yaw = metrics(net, vx, vy)
            history.append(
                {
                    "method": method,
                    "budget": budget,
                    "pool": seed,
                    "step": step + 1,
                    "loss": torch.stack(losses).mean().item(),
                    "train_xy_mm": train_xy,
                    "train_yaw_deg": train_yaw,
                    "scara_val_xy_mm": dev_xy,
                    "scara_val_yaw_deg": dev_yaw,
                }
            )
            training_mode(net, method)
            losses = []
    if any(not torch.equal(old, net.encoder.state_dict()[k]) for k, old in frozen.items()):
        raise RuntimeError("Frozen encoder changed")
    weights = {k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
    target = path(method, budget, seed)
    np.savez(target, **weights)
    return history, {
        "method": method,
        "budget": budget,
        "pool": seed,
        "trainable": sum(p.numel() for p in params),
        "seconds": round(perf_counter() - start, 3),
        "sha256": digest(target),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the training benchmark")
    src = source.load_data("cuda")
    tgt = target_data("cuda")
    (ad.OUT / "weights").mkdir(exist_ok=True)
    info = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "steps": STEPS,
        "target_batch": BATCH,
        "joint_source_batch": BATCH,
        "lr": LR,
        "base_sha256": digest(ad.BASE),
        "so101_sha256": digest(ad.OUT / "so101.npz"),
        "scara_sha256": digest(source.OUT / "demos.npz"),
    }
    history, models = [], []
    for method, budget, pool in ad.policies():
        if method == "zero":
            continue
        curve, stats = fit(method, budget, pool, src, tgt)
        history.extend(curve)
        models.append(stats)
        print(len(models), method, budget, pool, stats["seconds"], flush=True)
    info.update(
        peak_mib=round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        seconds=round(sum(m["seconds"] for m in models), 3),
    )
    save(ad.OUT / "training.csv", history)
    save(ad.OUT / "weights.csv", models)
    (ad.OUT / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
