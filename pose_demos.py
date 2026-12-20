"""Week 10. Pair a marked expert view and a sticker-free render at the same state."""

import argparse
import copy
import csv
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image

import planar as p
from study import save

OUT = p.ROOT / "week10"
MARKS = ("red", "navy", "lime", "pink")
TRAIN, DEV = 2048, 256
SIZE = 112


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def prepare(robot):
    m = p.model(robot)
    if np.any(m.geom_group == 5):
        raise ValueError("Reserved group already in use")
    for key in MARKS:
        m.geom(key).group[0] = 5
    return m, p.pickup(m, robot)


def render(m, d, v, *, marked=False):
    view = copy.copy(d)
    p.mj.mj_forward(m, view)
    opt = p.mj.MjvOption()
    opt.geomgroup[5] = int(marked)
    v.update_scene(view, camera="pose", scene_option=opt)
    return v.render()


def crop(rgb):
    return np.asarray(Image.fromarray(rgb[16:464, 96:544]).resize((SIZE, SIZE), Image.Resampling.BOX))


def episode(i):
    seed = 1001 if i < TRAIN else 1002
    rng = np.random.default_rng([seed, i])
    return rng.uniform(-1, 1, 3) * [16, 14, 24], rng.uniform(-1, 1, 3) * [7, 6, 10]


def collect(indices, *, robot="scara", scenario=episode):
    m, shot = prepare(robot)
    records = []
    with p.mj.Renderer(m, 480, 640) as v:
        for i in indices:
            pose, drift = scenario(i)
            a = p.Branch(m, robot, shot, pose)
            for stage, z in enumerate((p.HEIGHT, p.RELEASE)):
                label = p.estimate(render(m, a.d, v, marked=True), z)
                if label is None:
                    raise ValueError(f"Missing expert label {i} stage {stage}")
                rgb = crop(render(m, a.d, v))
                cmd = p.command("servo", a.pose, label)
                records.append(
                    (
                        dict(
                            frame=2 * i + stage,
                            episode=i,
                            split="train" if i < TRAIN else "val",
                            stage=stage,
                            **p.fields("label", label),
                            **p.fields("cmd", cmd),
                        ),
                        rgb,
                    )
                )
                if stage == 0:
                    a.move(120, pose=cmd, wait=40)
                    a.move(168, z=p.RELEASE, slot=pose + drift, wait=32)
    return records


def generate(jobs):
    groups = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = [pool.submit(collect, range(i, TRAIN + DEV, jobs * 4)) for i in range(jobs * 4)]
        for task in as_completed(tasks):
            groups.extend(task.result())
            print(len(groups), "frames", flush=True)
    groups.sort(key=lambda t: t[0]["frame"])
    OUT.mkdir(exist_ok=True)
    save(OUT / "labels.csv", p.vision.clean([r for r, _ in groups]))
    np.savez_compressed(OUT / "demos.npz", rgb=np.stack([rgb for _, rgb in groups]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    generate(parser.parse_args().jobs)
