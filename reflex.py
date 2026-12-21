"""Week 18 transfer policy. Two calibrated RGB observations, encoders and skill tokens."""

from collections import deque

import numpy as np

import continuous_data as data
from continuous_encoder import tool_pose

OUT = data.p.ROOT / "week18"
ACTIONS = ("straight", "north", "south", "hold", "retry", "ask_busy", "ask_reject")
SKILLS = ("检查抓取", "向基座侧绕行", "向外侧绕行")
DT = 0.1
CAMERA = 192
MM_PX = 2 * (240 - 7) * np.tan(np.deg2rad(24)) / CAMERA
# Proprioception uses forward kinematics in the transfer frame, not the part pose.
SCALE = np.array([60, 40, 10, 60, 40, 10, 115, 45, 5, 1.5, 1], dtype="f")


def marker(rgb):
    """Project the visible front of the magenta obstacle to the corridor Y axis."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = (r > 135) & (b > 135) & (g < 90)
    cols = np.flatnonzero(mask.sum(0) >= 5)
    if len(cols) < 4:
        return np.zeros(2)
    return np.array([(cols.mean() - (CAMERA - 1) / 2) * MM_PX, len(cols) * MM_PX])


def encoders(m, joints):
    xy = tool_pose(m, "scara", joints)[:2] + [data.p.DROP * 1000, 0]
    return np.r_[xy, joints[2] * 1000 - 83, joints[4:6].mean() * 1000 - 16.5]


def features(previous, current, enc, attempt):
    # A missing observation does not imply a jump from the optical center.
    delta = current - previous if current[1] and previous[1] else np.zeros(2)
    return np.r_[previous, delta[0], current, delta[1], enc, attempt].astype("f") / SCALE


class Reflex:
    def __init__(self, model, mode="full"):
        self.model, self.mode = model, mode
        self.history = deque(maxlen=2)

    def infer(self, rgb, enc, skill, attempt):
        import torch

        now = marker(rgb)
        self.history.append(now)
        before = now if self.mode == "single" else self.history[0]
        if self.mode == "blind":
            before = now = np.zeros(2)
        if self.mode == "no_joints":
            enc = np.array([-115, 0, 0, 1.5])
        if self.mode == "no_instruction" and skill:
            skill = 1
        x = features(before, now, enc, attempt)
        with torch.inference_mode():
            scores = self.model(torch.from_numpy(x[None]), torch.tensor([skill]))[0]
        return ACTIONS[int(scores.argmax())], now


def network():
    import torch
    from torch import nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.skill = nn.Embedding(len(SKILLS), 8)
            self.net = nn.Sequential(
                nn.Linear(19, 96),
                nn.SiLU(),
                nn.Linear(96, 96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
                nn.Linear(48, len(ACTIONS)),
            )

        def forward(self, x, skill):
            return self.net(torch.cat([x, self.skill(skill)], dim=-1))

    return Policy()


def load():
    import torch

    net = network()
    with np.load(OUT / "policy.npz") as f:
        net.load_state_dict({k: torch.from_numpy(v) for k, v in f.items()})
    return net.eval()
