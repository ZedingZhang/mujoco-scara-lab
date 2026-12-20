"""Supervise an image-only planar (dx,dy,yaw) residual regressor with planar teacher labels."""

import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pose_demos import DEV, OUT, TRAIN, crop, read
from study import save

VARIANTS = ("plain", "aug", "mask")
SCALE = (10.0, 10.0, 15.0)
SEED = 1003
BATCH = 128
EPOCHS = 65


class PoseCNN(nn.Module):
    """Shared convolutional features with three continuous output coordinates."""

    def __init__(self):
        super().__init__()
        layers = []
        inputs = 3
        for width in (16, 24, 32, 48):
            layers.extend(
                [
                    nn.Conv2d(
                        inputs, width, 5 if inputs == 3 else 3, 2, 2 if inputs == 3 else 1, bias=False
                    ),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            inputs = width
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(48 * 7 * 7, 128), nn.SiLU(), nn.Linear(128, 3)
        )

    def forward(self, x):
        return self.head(self.encoder(x - 0.5))


def load_data(device):
    labels = read("labels")
    with np.load(OUT / "demos.npz", allow_pickle=False) as archive:
        data = archive["rgb"]
    if len(data) != 2 * (TRAIN + DEV) or len(labels) != len(data):
        raise ValueError("Partial demonstration set")
    for i, r in enumerate(labels):
        if (
            int(r["frame"]) != i
            or int(r["episode"]) != i // 2
            or r["split"] != ("train" if i < 2 * TRAIN else "val")
        ):
            raise ValueError("Broken trajectory split")
    x = torch.from_numpy(data).to(device).permute(0, 3, 1, 2).float() / 255.0
    y = torch.tensor(
        [[float(r["label_" + k]) for k in ("x", "y", "yaw")] for r in labels], device=device
    )
    y = y / y.new_tensor(SCALE)
    return x[: 2 * TRAIN], y[: 2 * TRAIN], x[2 * TRAIN :], y[2 * TRAIN :]


def augment(x, y):
    n = len(x)
    # Paired reflection changes signs of global X and yaw. Crop shifts are
    # deliberately left unlabelled to teach robustness to camera registration.
    sign = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    theta = x.new_zeros(n, 2, 3)
    theta[:, 0, 0] = sign
    theta[:, 1, 1] = 1
    theta[:, :, 2].uniform_(-0.045, 0.045)
    x = F.grid_sample(
        x,
        F.affine_grid(theta, x.shape, align_corners=False),
        padding_mode="border",
        align_corners=False,
    )
    x = (
        x
        * x.new_empty(n, 1, 1, 1).uniform_(0.60, 1.25)
        * x.new_empty(n, 3, 1, 1).uniform_(0.78, 1.22)
    )
    x = (x + 0.012 * torch.randn_like(x)).clamp(0, 1)
    return x, y * torch.stack((sign, torch.ones_like(sign), sign), dim=1)


def masks(x):
    """Two soft color masks. Suppress the central wrist above the orange part."""
    r, g, b = x.unbind(1)
    part = ((r - 1.55 * g) * 5).clamp(0, 1) * ((g - b) * 10).clamp(0, 1)
    fixture = ((g - 1.75 * r) * 6).clamp(0, 1) * ((b - r) * 6).clamp(0, 1)
    coords = torch.arange(x.shape[2], device=x.device, dtype=x.dtype)
    mass = part.sum((1, 2)).clamp(min=1)
    u = (part.sum(1) * coords).sum(1) / mass
    v = (part.sum(2) * coords).sum(1) / mass
    above = coords[None, :, None] < v[:, None, None] - 5
    middle = (coords[None, None, :] - u[:, None, None]).abs() < 16
    fixture = fixture.masked_fill((above & middle) | (coords[None, :, None] < 40), 0.0)
    return torch.stack((part, fixture, part + fixture), 1)


def train(variant, data):
    torch.manual_seed(SEED)
    x, y, v, t = data
    if variant == "mask":
        x = torch.cat([masks(t) for t in x.split(BATCH)])
        v = masks(v)
    net = PoseCNN().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00004)
    order = torch.Generator(device=x.device).manual_seed(SEED)
    best = None
    history = []
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        net.train()
        losses = []
        for ix in torch.randperm(len(x), device=x.device, generator=order).split(BATCH):
            a, b = x[ix], y[ix]
            if variant in ("aug", "mask"):
                a, b = augment(a, b)
            opt.zero_grad(set_to_none=True)
            pred = net(a.contiguous(memory_format=torch.channels_last))
            loss = F.smooth_l1_loss(pred, b, beta=0.1)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        lr.step()
        net.eval()
        with torch.no_grad():
            pred = net(v)
            score = F.smooth_l1_loss(pred, t, beta=0.1).item()
            err = (pred - t) * t.new_tensor(SCALE)
            dist = err[:, :2].norm(dim=1)
            yaw = err[:, 2].abs()
            row = {
                "variant": variant,
                "epoch": epoch,
                "train_loss": float(torch.stack(losses).mean()),
                "val_loss": score,
                "xy_mm": dist.mean().item(),
                "yaw_deg": yaw.mean().item(),
                "high_xy_mm": dist[::2].mean().item(),
                "low_xy_mm": dist[1::2].mean().item(),
                "high_yaw_deg": yaw[::2].mean().item(),
                "low_yaw_deg": yaw[1::2].mean().item(),
            }
            history.append(row)
            if epoch % 5 == 0:
                print(variant, epoch, round(row["xy_mm"], 3), round(row["yaw_deg"], 3), flush=True)
            if best is None or score < best["val_loss"]:
                best = row
                state = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    np.savez(OUT / (variant + ".npz"), **state)
    return history, dict(**best, seconds=round(time.perf_counter() - start, 3))


class Predictor:
    def __init__(self, variant, *, weights=None):
        self.variant = variant
        self.net = PoseCNN()
        with np.load(weights or OUT / (variant + ".npz"), allow_pickle=False) as f:
            self.net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, rgb):
        image = torch.from_numpy(crop(rgb).copy()).permute(2, 0, 1)[None].float() / 255.0
        if self.variant == "mask":
            image = masks(image)
        return self.net(image)[0].numpy() * np.asarray(SCALE)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    data = load_data("cuda")
    history = []
    info = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "parameters": sum(t.numel() for t in PoseCNN().parameters()),
        "seed": SEED,
        "batch": BATCH,
        "epochs": EPOCHS,
        "train_frames": len(data[0]),
        "val_frames": len(data[2]),
        "dataset_sha256": hashlib.sha256((OUT / "demos.npz").read_bytes()).hexdigest(),
    }
    for variant in VARIANTS:
        curve, selected = train(variant, data)
        history.extend(curve)
        info[variant] = selected
        save(OUT / "training.csv", history)
    info["peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 2)
    (OUT / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
