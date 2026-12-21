"""Batch-one CUDA demo and synchronized timing. No precomputed goal at inference."""

import argparse
from time import perf_counter_ns

import numpy as np
import torch
from PIL import Image

import chunk_data as c
import chunk_sim
import continuous_model as local
import vla_model as vlm
from chunk_model import model
from chunk_predict import smooth
from study import save


class Motion:
    """Local perception and actions, independent of the source of the slot decision."""

    def __init__(self, methods=c.METHODS):
        self.local = local.load("cuda")
        self.heads = {k: model(k, weights=True) for k in methods}
        self.profile = torch.tensor(c.PROFILE, dtype=torch.float32, device="cuda")[None, :, None]

    def actions(self, name, x):
        if name == "flow2":
            return self.heads["flow"](x, steps=2)
        if name == "filtered":
            return smooth(self.heads["flow"](x))
        return self.heads[name](x)


class Pipeline(Motion):
    def __init__(self):
        self.processor, self.vlm = vlm.load(adapter="bilingual")
        self.vocab = vlm.vocabulary(self.processor, self.vlm)
        super().__init__()

    def scores(self, rgb, text, joint=True):
        if joint:
            content = [{"type": "image"}, {"type": "text", "text": text + vlm.QUESTION}]
            prompt = self.processor.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
            )
            batch = self.processor(
                images=[Image.fromarray(rgb[0])], text=prompt, return_tensors="pt"
            )
            ids, mask = batch.input_ids.cuda(), batch.attention_mask.cuda()
            vision = self.vlm.get_image_features(
                batch.pixel_values.to("cuda", vlm.TYPE), batch.pixel_attention_mask.cuda()
            )
        else:
            ids, mask = vlm.tokens(self.processor, [text])
            vision = vlm.encode(self.processor, self.vlm, rgb)
        h = vlm.forward(self.vlm, vision, ids, mask)
        return h @ self.vocab.T

    def select(self, rgb, text, joint=True):
        return self.scores(rgb, text, joint).argmax(-1)

    def perceive(self, rgb, text, joint=True):
        index = self.select(rgb, text, joint)
        patches = local.crops(torch.from_numpy(rgb).cuda())
        all_res = self.local.visual(patches.flatten(0, 1))
        res = all_res.index_select(0, index) * self.local.local / c.SCALE
        one_hot = (torch.arange(4, device="cuda") == index[:, None]).float()
        return torch.cat([one_hot, res], dim=-1), self.profile * self.local.anchors.index_select(
            0, index
        )[:, None]

    def plan(self, name, rgb, text, joint=True):
        x, base = self.perceive(rgb, text, joint)
        return (base + c.SCALE * self.actions(name, x))[0].cpu().numpy()


def timed(fn):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    return (perf_counter_ns() - start) / 1e6


@torch.inference_mode()
def benchmark(pipe, images):
    from collections import defaultdict

    rows = [r for r in c.data.read("labels") if r["split"] in ("test", "shift")]
    rng = np.random.default_rng(1520)
    by_arm = defaultdict(list)
    for idx, r in enumerate(rows):
        by_arm[r["robot"]].append((idx, r))
    for group in by_arm.values():
        rng.shuffle(group)
    methods = (*c.METHODS, "flow2", "filtered")
    readings = []
    conditions = torch.from_numpy(c.evaluation(("test", "shift"))[1]).cuda()
    for part, warm, n in [("head", 40, 300), ("full", 8, 64)]:
        for j in range(-warm, n):
            arm = c.data.p.ROBOTS[j % 2]
            idx, row = by_arm[arm][j // 2]
            i = int(row["frame"])
            rgb = images[i : i + 1]
            x = conditions[idx : idx + 1]
            for method in rng.permutation(methods):

                def run(method=method, rgb=rgb, text=row["instruction"], x=x, part=part):
                    if part == "head":
                        pipe.actions(method, x)
                    else:
                        pipe.plan(method, rgb, text, joint=False)

                ms = timed(run)
                if j >= 0:
                    readings.append(
                        {
                            "scope": part,
                            "method": method,
                            "trial": j,
                            "robot": arm,
                            "frame": i,
                            "slot": row["slot"],
                            "ms": ms,
                        }
                    )
    save(c.OUT / "timings.csv", readings)
    summary = []
    for part in ("head", "full"):
        for method in methods:
            for robot in ("all", *c.data.p.ROBOTS):
                times = [
                    r["ms"]
                    for r in readings
                    if (r["scope"], r["method"]) == (part, method)
                    and (robot == "all" or r["robot"] == robot)
                ]
                summary.append(
                    {
                        "scope": part,
                        "method": method,
                        "robot": robot,
                        "n": len(times),
                        "p50_ms": np.median(times),
                        "p95_ms": np.quantile(times, 0.95),
                    }
                )
    save(c.OUT / "latency.csv", c.data.p.vision.clean(summary))


@torch.inference_mode()
def compare(pipe, images):
    """Interleave equivalent image/text paths with matched noise at batch size one."""
    rng = np.random.default_rng(1522)
    rows, _, _, _ = c.evaluation(("test", "shift"))
    sample = np.column_stack(
        [rng.choice(256, 20, replace=False), 256 + rng.choice(256, 20, replace=False)]
    ).flatten()
    log = []
    for i, j in enumerate(sample):
        r = rows[j]
        frame = int(r["frame"])
        for method in rng.permutation(c.METHODS):
            paths, times = {}, {}
            for joint in rng.permutation([False, True]):
                torch.manual_seed(1600 + i)
                torch.cuda.synchronize()
                start = perf_counter_ns()
                paths[joint] = pipe.plan(method, images[frame : frame + 1], r["instruction"], joint)
                torch.cuda.synchronize()
                times[joint] = (perf_counter_ns() - start) / 1e6
            diff = abs(paths[True] - paths[False]).max()
            if diff > 1e-5:
                raise ValueError(f"Changed action {diff}")
            if i >= 8:
                log.append(
                    {
                        "method": method,
                        "robot": r["robot"],
                        "frame": frame,
                        "slot": r["slot"],
                        "original_ms": times[False],
                        "joint_ms": times[True],
                        "max_delta": diff,
                    }
                )
    save(c.OUT / "joint.csv", log)
    for name in c.METHODS:
        print(
            name,
            [
                np.quantile([a[k] for a in log if a["method"] == name], [0.5, 0.95])
                for k in ("original_ms", "joint_ms")
            ],
        )


@torch.inference_mode()
def main(args):
    images = np.load(c.data.OUT / "images.npz")["rgb"]
    pipe = Pipeline()
    torch.manual_seed(1521)
    if args.compare:
        return compare(pipe, images)
    if args.benchmark:
        return benchmark(pipe, images)
    frame = args.frame
    row = c.data.read("labels")[4 * frame]
    path = pipe.plan(args.method, images[frame : frame + 1], args.instruction)
    print("Waypoints (mm, mm, deg)", path.round(3))
    robot = row["robot"]
    spec = list(c.data.specs())[int(row["scene"])]
    m = c.data.cell.model(robot)
    shot = chunk_sim.sim.prepare(m, robot, spec)
    target = c.data.scene(spec)[1][c.data.cell.LETTERS.index(args.expected)]
    result, _ = chunk_sim.execute(m, robot, shot, spec, target, path)
    print(robot, args.instruction, c.data.p.vision.clean([result])[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--frame", type=int, choices=range(352, 480), default=459)
    parser.add_argument("--instruction", default="把零件送到蓝色位置。")
    parser.add_argument("--expected", choices="ABCD", default="D", help="Scoring only")
    parser.add_argument("--method", choices=(*c.METHODS, "flow2", "filtered"), default="flow")
    main(parser.parse_args())
