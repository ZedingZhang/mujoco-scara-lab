"""Train small RGB residual policies. The test scenarios are never loaded here."""
import csv
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from demos import OUT, crops
from study import save

SEEDS = (41, 42, 43)
VARIANTS = ("plain", "aug")
EPOCHS = 40
BATCH = 128


class TinyBC(nn.Module):
    """Two learned spatial distributions and a marker visibility classifier."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1), nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 1), nn.SiLU(), nn.Conv2d(16, 3, 1))
        self.register_buffer("columns", torch.arange(64, dtype=torch.float32) - 31.5)
        self.scale = nn.Parameter(torch.tensor([1.2, 1.2]))

    def forward(self, image):
        features = self.features(image)
        regions = torch.stack((features[:, 0, :24], features[:, 1, 24:]), dim=1)
        mass = regions.flatten(2).softmax(-1).view_as(regions).sum(2)
        x = (mass * self.columns).sum(-1) * self.scale
        visible = features[:, 2, 24:].flatten(1).amax(1)
        return x[:, 1]-x[:, 0], visible


def load_data(device):
    with (OUT/"labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    raw = np.load(OUT/"expert.npz", allow_pickle=False)["rgb"]
    if len(raw) != len(labels) or any(int(r["frame"]) != i for i, r in enumerate(labels)):
        raise ValueError("Images and teacher labels are not aligned")
    train = [r["split"] == "train" for r in labels]
    mask = torch.tensor(train, device=device)
    x = torch.from_numpy(raw).to(device).permute(0, 3, 1, 2).float()/255
    y = torch.tensor([float(r["residual_mm"] or 0) for r in labels], device=device)
    valid = torch.tensor([float(r["valid"]) for r in labels], device=device)
    return [(x[i], y[i], valid[i]) for i in (mask, ~mask)]


def augment(x):
    # Sensor response only: no change in relative position or teacher visibility.
    brightness = x.new_empty((len(x), 1, 1, 1)).uniform_(.45, 1.25)
    channels = x.new_empty((len(x), 3, 1, 1)).uniform_(.75, 1.25)
    return (x*brightness*channels + .012*torch.randn_like(x)).clamp_(0, 1)


def loss(pred, logit, y, valid):
    error = F.smooth_l1_loss(pred, y, reduction="none", beta=.5)
    cls = F.binary_cross_entropy_with_logits(logit, valid, weight=1+3*(1-valid))
    return (error*valid).sum()/valid.sum().clamp_min(1) + .5*cls


def weights(net):
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def fit(variant, seed, train, dev, device):
    torch.manual_seed(seed)
    net = TinyBC().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00015)
    x, y, valid = train
    dx, dy, dv = dev
    history, best = [], None
    order_rng = torch.Generator(device=device).manual_seed(seed)
    for epoch in range(1, EPOCHS+1):
        net.train()
        losses = []
        for ix in torch.randperm(len(x), generator=order_rng, device=device).split(BATCH):
            batch = augment(x[ix]) if variant == "aug" else x[ix]
            optimizer.zero_grad(set_to_none=True)
            objective = loss(*net(batch), y[ix], valid[ix])
            objective.backward()
            optimizer.step()
            losses.append(objective.detach()*len(ix))
        net.eval()
        with torch.no_grad():
            pred, logit = net(dx)
            errors = (pred-dy).abs()[dv.bool()]
            row = dict(variant=variant, seed=seed, epoch=epoch,
                       train_loss=float(torch.stack(losses).sum()/len(x)),
                       dev_loss=float(loss(pred, logit, dy, dv)),
                       dev_mae_mm=float(errors.mean()), dev_p95_mm=float(errors.quantile(.95)),
                       dev_wrong_visibility=int(((logit >= 0) != dv.bool()).sum()))
            history.append(row)
            if best is None or row["dev_loss"] < best[0]["dev_loss"]:
                best = (row, weights(net))
    return history, best


def load_net(variant):
    net = TinyBC()
    with np.load(OUT/(variant+".npz"), allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    return net.eval()


class Policy:
    """CPU inference for multiprocess MuJoCo rollouts. No pose/teacher input."""
    def __init__(self, variant):
        self.net = load_net(variant)

    @torch.inference_mode()
    def __call__(self, rgb):
        x = torch.from_numpy(crops(rgb).copy()).permute(2, 0, 1)[None].float()/255
        delta, logit = self.net(x)
        return float(delta.item()), float(logit.sigmoid().item())


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The training experiment requires a CUDA GPU")
    device = torch.device("cuda:0")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    info = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, params=sum(p.numel() for p in TinyBC().parameters()),
                epochs=EPOCHS, batch=BATCH, seeds=SEEDS)
    print(info, flush=True)
    train, dev = load_data(device)
    start = time.perf_counter()
    history = []
    for variant in VARIANTS:
        choices = []
        for seed in SEEDS:
            rows, choice = fit(variant, seed, train, dev, device)
            history.extend(rows)
            choices.append(choice)
            print(choice[0], flush=True)
        best, state = min(choices, key=lambda pair: pair[0]["dev_loss"])
        np.savez_compressed(OUT/(variant+".npz"), **state)
        info[variant] = best
    torch.cuda.synchronize()
    info.update(seconds=round(time.perf_counter()-start, 2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 2))
    save(OUT/"training.csv", history)
    (OUT/"training.json").write_text(json.dumps(info, indent=2)+"\n")
    print(info)


if __name__ == "__main__":
    main()
