"""Week 14: paired instructions on a displaced, rotated four-socket board."""

import csv
import itertools

import numpy as np

import vla_cell as cell
from study import save
from vla_cell import p

OUT = p.ROOT / "week14"
CENTER = cell.ACTIONS[:, :2].mean(0)
LOW = np.array([-35.0, -23.0, -9.0])
HIGH = np.array([52.0, 72.0, 9.0])
SPLITS = ("train", "val", "test", "shift")
GROUPS = list(itertools.permutations([1, 2, 3]))
LANG = (
    "Place the part in the {} socket.",
    "选择{}色夹具。",
    "Move it to the {} slot.",
    "把零件送到{}色位置。",
)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def specs():
    for split, groups, n in [
        ("train", range(4), 20),
        ("val", [4], 8),
        ("test", [5], 8),
        ("shift", [5], 8),
    ]:
        for g in groups:
            for shift in range(4):
                for i in range(n):
                    yield split, g, shift, i


def scene(spec):
    split, g, shift, i = spec
    rng = np.random.default_rng([1410, SPLITS.index(split), g, shift, i])
    layout = tuple((x + shift) % 4 for x in (0, *GROUPS[g]))
    # Keep physical gaps between the 64 x 80 mm socket footprints.
    for _ in range(2000):
        angle = rng.uniform(-5, 5) if split != "shift" else rng.choice([-1, 1]) * rng.uniform(5, 7)
        t = rng.uniform(-4, 4, 2) if split != "shift" else rng.uniform(-5, 5, 2)
        local = rng.uniform(-1, 1, (4, 3)) * [0.75, 0.75, 1.5]
        xy = (cell.ACTIONS[:, :2] - CENTER + local[:, :2]) @ p.rotation(angle).T + CENTER + t
        goals = np.column_stack((xy, local[:, 2] + angle))
        # A shared admissible workspace prevents overlap with the SO-101 pickup.
        if (goals >= LOW).all() and (goals <= HIGH).all() and xy[2, 0] >= -31.5 and xy[0, 1] <= 70:
            return layout, goals
    raise RuntimeError(f"Could not place board {spec}")


def setup(m, d, spec):
    layout, goals = scene(spec)
    split, g, s, i = spec
    rng = np.random.default_rng([1411, SPLITS.index(split), g, s, i])
    # The first four mocap bodies are sockets. Other bodies can carry moving obstacles.
    d.mocap_pos[:4, :2] = [p.DROP, p.arm.Y] + goals[:, :2] * 0.001
    for k, (color, yaw) in enumerate(zip(layout, goals[:, 2], strict=True)):
        half = np.deg2rad(yaw) / 2
        d.mocap_quat[k] = [np.cos(half), 0, 0, np.sin(half)]
        rgb = cell.RGB[color] * rng.uniform(0.77, 1.04, 3)
        for j in range(4):
            m.geom(f"socket{k}_{j}").rgba[:3] = rgb
    p.mj.mj_forward(m, d)


def photo(m, d, v, spec):
    setup(m, d, spec)
    v.update_scene(d, camera="board")
    return sensor(v.render(), spec)


def sensor(rgb, spec, frame=0):
    split, g, s, i = spec
    seed = [1412, SPLITS.index(split), g, s, i]
    rng = np.random.default_rng(seed if frame == 0 else [*seed, frame])
    if split == "shift":
        from PIL import Image, ImageFilter

        rgb = np.array(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(0.8)))
        return np.clip(rgb * rng.uniform(0.72, 1.15) + rng.normal(0, 4, rgb.shape), 0, 255).astype(
            np.uint8
        )
    return np.clip(rgb * rng.uniform(0.83, 1.1), 0, 255).astype(np.uint8)


def instruction(spec, color):
    split, g, s, i = spec
    k = (i + s + g) % 2
    if split in ("test", "shift"):
        k += 2
    return LANG[k].format("红绿蓝黄"[color] if k % 2 else cell.COLORS[color])


def generate():
    OUT.mkdir(exist_ok=True)
    images, rows = [], []
    for robot in p.ROBOTS:
        m = cell.model(robot)
        d = cell.parked(m, robot)
        with p.mj.Renderer(m, 320, 320) as v:
            for sid, spec in enumerate(specs()):
                split = spec[0]
                if robot == "so101" and split not in ("test", "shift"):
                    continue
                idx = len(images)
                images.append(photo(m, d, v, spec))
                layout, goals = scene(spec)
                for color in range(4):
                    slot = layout.index(color)
                    rows.append(
                        dict(
                            frame=idx,
                            robot=robot,
                            scene=sid,
                            split=split,
                            slot=slot,
                            instruction=instruction(spec, color),
                            **p.fields("goal", goals[slot]),
                        )
                    )
    np.savez_compressed(OUT / "images.npz", rgb=np.stack(images))
    save(OUT / "labels.csv", p.vision.clean(rows))
    print(len(images), "frames", len(rows), "requests")


if __name__ == "__main__":
    generate()


def disturbance(scene):
    # External change to a Cartesian waypoint. It affects both arms and all four instructions alike.
    rng = np.random.default_rng([1414, int(scene)])
    return rng.choice([-1, 1], 3) * rng.uniform([1.0, 1.0, 1.5], [3.0, 3.0, 4.0])
