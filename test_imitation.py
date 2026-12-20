"""Tests for the demonstration split, sensor-only inference and paired evaluation."""
import csv
import importlib.util
import json
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from benchmark import METHODS, DOMAINS, STRESS_METHODS, cases, stress_cases, sensor_shift, summary
from demos import OUT, crops, records
from vision import mj, model, rollout, detect


def read(file):
    with (OUT/(file+".csv")).open() as f:
        return list(csv.DictReader(f))


class ImitationTest(unittest.TestCase):
    def test_labels_and_split(self):
        data = np.load(OUT/"expert.npz", allow_pickle=False)["rgb"]
        labels = read("labels")
        episodes = {r["episode"]: r["split"] for r in read("episodes")}
        self.assertEqual(Counter(episodes.values()), {"train": 1200, "dev": 200})
        self.assertEqual(data.shape, (len(labels), 48, 64, 3))
        self.assertEqual(data.dtype, np.uint8)
        train = set()
        dev = set()
        for i, row in enumerate(labels):
            self.assertEqual(int(row["frame"]), i)
            self.assertEqual(episodes[row["episode"]], row["split"])
            (train if row["split"] == "train" else dev).add(data[i].tobytes())
            if int(row["valid"]):
                self.assertAlmostEqual(float(row["residual_mm"]),
                                       float(row["marker_mm"])-float(row["part_mm"]), places=5)
            else:
                self.assertEqual(row["residual_mm"], "")
        self.assertFalse(train & dev)
        source = {s for _, _, s in records()}
        self.assertEqual(len(source), 1400)
        primary = {s for _, _, s in cases()}
        extra = {s for _, _, s in stress_cases()}
        self.assertFalse(source & (primary | extra))
        self.assertFalse(primary & extra)

    def test_no_hover_teacher(self):
        m = model()
        scene = next(s for _, _, s in cases() if s.occlusion == "clear")
        observed = []

        def refuse(rgb):
            observed.append(crops(rgb))
            return 0., 0.

        with mj.Renderer(m, 480, 640) as sensor, patch("vision.detect", wraps=detect) as teacher:
            result, _ = rollout(m, sensor, scene, "servo", hover=refuse)
        self.assertEqual(teacher.call_count, 1)  # only initial planning
        self.assertEqual(len(observed), 2)
        self.assertEqual(result["outcome"], "reject")
        self.assertIsNone(result["release_error_mm"])
        self.assertGreater(result["final_z_mm"], 60)

    def test_sensor_shift(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[150, 350] = 200
        self.assertEqual(sensor_shift(image, "shift", 0)[180, 322, 0], 200)
        self.assertEqual(sensor_shift(image, "dim", 0)[150, 350, 0], 76)

    def test_paired_rollouts(self):
        self.check_pairs("", cases(), METHODS, len(DOMAINS))
        self.check_pairs("stress_", stress_cases(), STRESS_METHODS, 1)

    def check_pairs(self, prefix, tasks, methods, domains):
        rows = read(prefix+"rollouts")
        keys = {(int(r["case"]), r["domain"], r["method"]) for r in rows}
        self.assertEqual(len(keys), len(rows))
        self.assertEqual(keys, {(i, d, p) for i, d, _ in tasks for p in methods})
        commands = {}
        for r in rows:
            key = (r["case"], r["domain"])
            inputs = tuple(r[k] for k in ("start", "early", "late", "bias", "occlusion",
                                           "after", "scale", "initial_mm"))
            self.assertEqual(commands.setdefault(key, inputs), inputs)
            self.assertEqual(r["release_error_mm"] == "", r["outcome"] == "reject")
        groups = list(summary(rows))
        self.assertEqual(len(groups), domains*len(methods))
        for actual, expected in zip(groups, read(prefix+"scores"), strict=True):
            for key, value in actual.items():
                if value is None or isinstance(value, str):
                    self.assertEqual(value or "", expected[key])
                else:
                    self.assertAlmostEqual(value, float(expected[key]), places=5)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-cnn.txt")
    def test_selected_weights(self):
        from imitate import load_net, load_data, torch, VARIANTS
        torch.set_num_threads(1)
        info = json.loads((OUT/"training.json").read_text())
        x, y, valid = load_data("cpu")[1]
        for variant in VARIANTS:
            net = load_net(variant)
            with torch.inference_mode():
                residual, score = net(x)
            self.assertEqual(sum(p.numel() for p in net.parameters()), info["params"])
            mae = (residual-y).abs()[valid.bool()].mean().item()
            self.assertAlmostEqual(mae, info[variant]["dev_mae_mm"], delta=.002)
            self.assertEqual(int(((score >= 0) != valid.bool()).sum()),
                             info[variant]["dev_wrong_visibility"])
