"""Week 12: low-altitude marker-free sensing and corrections."""

import csv
from functools import lru_cache

import numpy as np

import adapt_data as ad
import pose_demos as demos
import silhouette

p = demos.p
OUT = p.ROOT / "week12"
BASE = ad.OUT / "weights" / "joint_200_1101.npz"
MEMBERS = 5
FEATURES = [
    "cnn_x",
    "cnn_y",
    "cnn_yaw",
    "geom_x",
    "geom_y",
    "geom_yaw",
    "slot_x",
    "slot_y",
    "slot_yaw",
    "cmd_x",
    "cmd_y",
    "cmd_yaw",
    "have_slot",
    "have_part",
    "so101",
    "tilt",
]
SCALE = np.array([10, 10, 15] * 4 + [1, 1, 1, 3])


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def cnn():
    import torch

    from pose_train import Predictor

    torch.set_num_threads(1)
    return Predictor("aug", weights=BASE)


def register(rgb):
    # SO-101's fixed pickup tray at the left edge, no simulator camera metadata.
    from PIL import Image

    xs = np.arange(33, 112)
    lines = []
    for y in (242, 393):
        strip = rgb[y - 38 : y + 39, 33:112, 1].astype(float)
        weights = np.maximum(98 - strip, 0)
        if (weights.sum(0) > 55).sum() < 74:
            return rgb, 0.0
        lines.append(y + (np.arange(-38, 39) @ weights) / np.maximum(1, weights.sum(0)))
    v = np.mean(lines, axis=0)
    slope, intercept = np.polyfit(xs, v, 1)
    theta = np.arctan(slope)
    c, s = np.cos(theta), np.sin(theta)
    if abs(theta) > 0.1:
        return rgb, 0.0
    # Offsets in the rectified image. Reference row centers 241.6 and 392.6.
    dy = c * (intercept - 239.5 + slope * 319.5) - (317.1 - 239.5)
    ys = np.arange(283, 344)
    dark = np.maximum(98 - rgb[283:344, 110:193, 1].astype(float), 0)
    if (dark.sum(1) > 100).sum() < 55:
        return rgb, 0.0
    u = (dark @ np.arange(110, 193)) / np.maximum(1, dark.sum(1))
    x = c * (u - 319.5) + s * (ys - 239.5) + 319.5
    y = -s * (u - 319.5) + c * (ys - 239.5) + 239.5 - dy
    dx = np.median(x - (154.85 - 0.194 * (y - 300)))
    if abs(dx) > 24 or abs(dy) > 24:
        return rgb, 0.0
    if max(abs(dx), abs(dy)) < 0.5 and abs(theta) < 0.001:
        return rgb, 0.0
    transform = (
        c,
        -s,
        320 + c * (dx - 320) - s * (dy - 240),
        s,
        c,
        240 + s * (dx - 320) + c * (dy - 240),
    )
    return np.asarray(
        Image.fromarray(rgb).transform(
            (640, 480), Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR
        )
    ), np.degrees(theta)


def features(rgb, cmd, robot):
    raw = cnn()(rgb)
    rgb, tilt = register(rgb) if robot == "so101" else (rgb, 0.0)
    # Use the week-10 support estimator, retaining separate pose estimates.
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    cyan = (r < 0.28 * g) & (g > 49) & (b > g * 1.04)
    cyan[:155] = False
    orange = (r > 115) & (g < 0.75 * r) & (g > 0.17 * r) & (b < 0.40 * g)
    rows, cols = np.nonzero(orange)
    if robot == "scara" and len(cols) > 800:
        u, v = int(np.median(cols)), int(np.median(rows))
        cyan[: max(v - 18, 170), max(0, u - 62) : u + 62] = False
    slot = silhouette.support(cyan, 0, (64, 80, 18))
    part = silhouette.support(orange, p.RELEASE - 6.5, (30, 20, 12)) if len(cols) > 800 else None
    valid = slot is not None and part is not None
    geom = slot - part if valid else raw
    prior = slot - cmd if slot is not None else raw
    return np.r_[raw, geom, prior, cmd, slot is not None, valid, robot == "so101", tilt]


def start(m, robot, shot, v, index, spec, record=None):
    _, pose, drift, optics = spec
    a = p.Branch(m, robot, shot, pose, record)
    img = p.sensor(demos.render(m, a.d, v), optics, 10000 + index, 0)
    cmd = p.command("servo", p.ZERO, cnn()(img))
    a.move(120, pose=cmd, wait=40)
    a.move(168, z=p.RELEASE, slot=pose + drift, wait=32)
    return a


def observe(a, v, index, optics, stage):
    im = p.sensor(demos.render(a.m, a.d, v), optics, 10000 + index, stage)
    return features(im, a.pose, a.robot)


def correct(a, delta):
    if np.linalg.norm(delta[:2]) <= 0.35 and abs(delta[2]) <= 0.5:
        return False
    target = p.command("servo", a.pose, delta)
    if np.allclose(target, a.pose):
        return False
    a.move(60, z=38, wait=20)
    a.move(120, pose=target, wait=40)
    a.move(60, z=p.RELEASE, wait=20)
    return True


@lru_cache(None)
def weights(round_id):
    with np.load(OUT / f"ensemble{round_id}.npz") as f:
        return dict(f)


def prior(x):
    # SO-101 tray alignment enables a command-relative fixture estimate.
    x = np.asarray(x)
    return np.where(((x[..., 14] > 0) & (x[..., 12] > 0))[..., None], x[..., 6:9], x[..., :3])


def inputs(x):
    z = x.copy()
    z[..., 3:6] -= x[..., :3]
    z[..., 6:9] -= x[..., :3]
    return np.clip(z / SCALE, -3, 3)


RES_SCALE = np.array([1.0, 1.0, 2.0])


def predict(x, round_id):
    w = weights(round_id)
    out = inputs(np.atleast_2d(x))
    for k in range(3):
        out = out @ w[f"w{k}"] + w[f"b{k}"]
        if k < 2:
            out = np.tanh(out)
    return out * RES_SCALE + prior(np.atleast_2d(x))
