"""Language-conditioned continuous action heads and commanded-state gripper policy."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import continuous_data as data
from continuous_data import cell

POSE_SCALE = (40.0, 45.0, 8.0)
LOCAL_SCALE = (8.0, 8.0, 8.0)


def crops(rgb):
    # Four overlapping views, calibrated once at the nominal socket centers.
    # Normalized chroma exposes boundaries across colors, without a segment ID.
    centers = ((101, 92), (218, 92), (101, 227), (218, 227))
    x = rgb.float().permute(0, 3, 1, 2)
    high = x.amax(1, keepdim=True)
    sat = (high - x.amin(1, keepdim=True)) / (high + 20.0)
    patches = torch.stack([sat[:, :, y - 72 : y + 72, x - 68 : x + 68] for x, y in centers], 1)
    return F.avg_pool2d(patches.flatten(0, 1), 2).reshape(-1, 4, 1, 72, 68)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(576))
        self.register_buffer("sd", torch.ones(576))
        self.register_buffer("anchors", torch.tensor(cell.ACTIONS, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(POSE_SCALE))
        self.register_buffer("local", torch.tensor(LOCAL_SCALE))
        self.register_buffer("center", torch.tensor([*data.CENTER, 0.0], dtype=torch.float32))
        self.direct = nn.Sequential(
            nn.Linear(576, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 3)
        )
        self.visual = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, 2, 1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(48 * 5 * 5, 96),
            nn.SiLU(),
            nn.Linear(96, 3),
        )
        self.attention = nn.Sequential(nn.Linear(576, 48), nn.SiLU(), nn.Linear(48, 4))
        self.grip = nn.Sequential(
            nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def predict(self, h, logits, x):
        # [boards, requests, hidden] and [boards, sockets, 1, 72, 68].
        z = ((h - self.mu) / self.sd).clamp(-6, 6)
        residual = self.visual(x.flatten(0, 1)).view(len(x), 4, 3)
        points = self.anchors + residual * self.local
        routing = (logits + self.attention(z).tanh()) / 0.5
        spatial = routing.softmax(-1) @ points
        direct = self.center + self.direct(z) * self.scale
        return direct, spatial, points, routing

    def opening(self, error, high):
        state = torch.cat((error.abs().clamp(max=10), high[..., None]), -1)
        return self.grip(state).squeeze(-1)


def load(device="cpu"):
    model = Policy()
    with np.load(data.OUT / "policy.npz") as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model.to(device).eval()


def jaw_states(n, device):
    # Expert commands at hover and near the release plane. Units: mm, mm, degrees.
    err = torch.rand(n, 3, device=device) * 2 - 1
    high = torch.rand(n, device=device) < 0.2
    err *= torch.where(high, 50.0, torch.where(torch.rand(n, device=device) < 0.5, 0.8, 4.0))[:, None]
    label = (~high) & (err[:, :2].norm(dim=1) <= 0.6) & (err[:, 2].abs() <= 0.75)
    return err, high.float(), label.float()
