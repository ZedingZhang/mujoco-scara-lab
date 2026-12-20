"""Teacher/student separation, model outputs, and paired closed-loop regression."""

import hashlib
import importlib.util
import json
import unittest

import numpy as np

import planar as p
import pose_demos as data
import pose_eval as bench
import silhouette

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestPose(unittest.TestCase):
    def test_split(self):
        info = json.loads((data.OUT / "training.json").read_text())
        path = data.OUT / "demos.npz"
        self.assertEqual(info["dataset_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path, allow_pickle=False) as f:
            x = f["rgb"]
        self.assertEqual(x.shape, (2 * (data.TRAIN + data.DEV), 112, 112, 3))
        labels = data.read("labels")
        self.assertEqual(len(labels), len(x))
        hashes = {"train": set(), "val": set()}
        for i, r in enumerate(labels):
            split = "train" if i < 2 * data.TRAIN else "val"
            self.assertEqual(
                (int(r["frame"]), int(r["episode"]), int(r["stage"]), r["split"]),
                (i, i // 2, i % 2, split),
            )
            hashes[split].add(hashlib.sha256(x[i]).digest())
        self.assertFalse(hashes["train"] & hashes["val"])

    def test_stickers_removed(self):
        m, d = data.prepare("scara")
        with p.mj.Renderer(m, 480, 640) as v:
            marked = data.render(m, d, v, marked=True)
            clean = data.render(m, d, v)
            self.assertIsNone(p.estimate(clean, p.HEIGHT))
            self.assertIsNotNone(p.estimate(marked, p.HEIGHT))
            for name in data.MARKS:
                m.geom(name).pos[2] -= 0.5
            np.testing.assert_array_equal(clean, data.render(m, d, v))
            self.assertGreater(np.sum(marked != clean), 400)
            self.assertIsNotNone(silhouette.estimate(clean, p.HEIGHT))
            self.assertIsNone(silhouette.estimate(np.zeros_like(clean), p.HEIGHT))

    def test_teacher_replay(self):
        with np.load(data.OUT / "demos.npz", allow_pickle=False) as f:
            rgb = f["rgb"]
        labels = data.read("labels")
        for row, img in data.collect([0, data.TRAIN]):
            i = row["frame"]
            self.assertLess(np.abs(rgb[i].astype(float) - img).mean(), 1.0)
            for k in ("label_x", "label_y", "label_yaw"):
                self.assertAlmostEqual(row[k], float(labels[i][k]), delta=0.2)

    def test_paired_scores(self):
        rows = data.read("runs")
        for row, saved in zip(
            p.vision.clean(list(bench.summary(rows))), data.read("scores"), strict=True
        ):
            self.assertEqual({k: "" if v is None else str(v) for k, v in row.items()}, saved)
        groups = {}
        for r in rows:
            key = r["case"], r["domain"]
            groups.setdefault(key, set()).add(
                tuple(
                    r[k]
                    for k in (
                        "initial_x",
                        "initial_y",
                        "initial_yaw",
                        "drift_x",
                        "drift_y",
                        "drift_yaw",
                        "roll_deg",
                        "mu",
                        "green",
                    )
                )
            )
            self.assertEqual(r["outcome"] == "reject", r["xy_mm"] == "")
            self.assertTrue(
                np.all(np.abs([float(r["command_" + s]) for s in ("x", "y", "yaw")]) <= p.RANGE)
            )
        self.assertTrue(all(len(g) == 1 for g in groups.values()))

    @unittest.skipUnless(HAS_TORCH, "Requires requirements-cnn.txt")
    def test_models(self):
        import torch

        import pose_train as tr

        torch.set_num_threads(1)
        info = json.loads((data.OUT / "training.json").read_text())
        _, _, x, y = tr.load_data("cpu")
        for variant in tr.VARIANTS:
            model = tr.Predictor(variant)
            self.assertEqual(sum(q.numel() for q in model.net.parameters()), info["parameters"])
            with torch.inference_mode():
                output = model.net(tr.masks(x) if variant == "mask" else x)
                self.assertEqual(tuple(output.shape), (len(x), 3))
                err = (output - y) * y.new_tensor(tr.SCALE)
                self.assertAlmostEqual(
                    float(err[:, :2].norm(dim=1).mean()), info[variant]["xy_mm"], delta=0.005
                )
                self.assertAlmostEqual(
                    float(err[:, 2].abs().mean()), info[variant]["yaw_deg"], delta=0.005
                )

    def test_fallback(self):
        rows = data.read("heldout_runs")
        self.assertTrue({r["case"] for r in rows}.isdisjoint(r["case"] for r in data.read("runs")))
        for row, saved in zip(
            p.vision.clean(list(bench.summary(rows, True))), data.read("heldout_scores"), strict=True
        ):
            self.assertEqual({k: "" if v is None else str(v) for k, v in row.items()}, saved)
        ref = {(r["robot"], r["case"]): r for r in rows if r["method"] == "contour"}
        for row in rows:
            if row["method"] == "fallback":
                old = ref[row["robot"], row["case"]]
                self.assertEqual("mask" in row["routes"], old["outcome"] == "reject")
                if "mask" not in row["routes"]:
                    self.assertEqual(row["outcome"], old["outcome"])
                    self.assertEqual(row["xy_mm"], old["xy_mm"])

    @unittest.skipUnless(HAS_TORCH, "Requires requirements-cnn.txt")
    def test_closed_loop(self):
        actual = bench.worker(("scara", [4], "clean"))
        expected = [
            r
            for r in data.read("runs")
            if (r["robot"], r["case"], r["domain"]) == ("scara", "4", "clean")
        ]
        for trial, row in zip(actual, expected, strict=True):
            self.assertEqual((trial["method"], trial["outcome"]), (row["method"], row["outcome"]))
            if row["xy_mm"]:
                self.assertAlmostEqual(trial["xy_mm"], float(row["xy_mm"]), delta=0.02)
                self.assertAlmostEqual(trial["yaw_deg"], float(row["yaw_deg"]), delta=0.05)
