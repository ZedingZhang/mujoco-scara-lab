"""Week 14 contracts: supervision, splits, differentiable actions and physical replay."""

import importlib.util
import json
import unittest

import numpy as np

import continuous_data as data
import continuous_encoder as enc
import continuous_sim as sim
from continuous_report import summarize

TORCH = importlib.util.find_spec("torch") is not None


class TestContinuous(unittest.TestCase):
    def test_split(self):
        rows = data.read("labels")
        self.assertEqual(len(rows), 1920)
        specs = list(data.specs())
        seen = set()
        for frame in range(480):
            group = rows[frame * 4 : frame * 4 + 4]
            self.assertEqual({int(r["slot"]) for r in group}, set(range(4)))
            r = group[0]
            spec = specs[int(r["scene"])]
            layout, goals = data.scene(spec)
            if r["split"] in ("train", "val"):
                self.assertEqual(r["robot"], "scara")
                seen.add(layout)
            else:
                self.assertNotIn(layout, seen)
            for row in group:
                slot = int(row["slot"])
                self.assertEqual(row["instruction"], data.instruction(spec, layout[slot]))
                np.testing.assert_allclose(goals[slot], sim.pose(row, "goal"), atol=1e-6)
        with np.load(data.OUT / "features.npz") as f:
            self.assertEqual(f["hidden"].shape, (1920, 576))
            self.assertEqual(f["logits"].shape, (1920, 4))

    @unittest.skipUnless(TORCH, "requires torch")
    def test_heads(self):
        import torch

        from continuous_actions import predict
        from continuous_model import load

        net = load()
        f = np.load(data.OUT / "features.npz")
        rgb = np.load(data.OUT / "images.npz")["rgb"][416:417]
        block = slice(416 * 4, 417 * 4)
        preds, weights = predict(net, rgb, f["hidden"][block][None], f["logits"][block][None])
        np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-6)
        recorded = {
            (r["instruction"], r["method"]): r for r in data.read("actions") if r["frame"] == "416"
        }
        for j, r in enumerate(data.read("labels")[block]):
            for method in ("direct", "spatial", "hard"):
                ref = recorded[r["instruction"], method]
                np.testing.assert_allclose(preds[method][0, j], sim.pose(ref, "pred"), atol=0.002)
        for e in ([0, 0, 0], [0.1, -0.2, 0.3], [1.3, 0.4, -1.2], [2, 3, 2]):
            prob = (
                net.opening(torch.tensor(e, dtype=torch.float32), torch.tensor(0.0)).sigmoid().item()
            )
            self.assertAlmostEqual(enc.opening(e), prob, places=5)
        info = json.loads((data.OUT / "runtime.json").read_text())
        self.assertEqual(sum(t.numel() for t in net.parameters()), info["parameters"])

    def test_scores(self):
        for rows, name in zip(summarize(), ("scores", "effects"), strict=True):
            saved = data.read(name)
            self.assertEqual(len(saved), len(rows))
            for r, ref in zip(rows, saved, strict=True):
                for k, v in r.items():
                    if isinstance(v, float):
                        self.assertAlmostEqual(v, float(ref[k]), places=5)
                    else:
                        self.assertEqual(str(v), ref[k])

    def test_encoder_replay(self):
        frame, slot = 416, 3
        r = next(
            r
            for r in data.read("actions")
            if int(r["frame"]) == frame and int(r["slot"]) == slot and r["method"] == "offset"
        )
        results, checks = enc.worker((r["robot"], [(int(r["scene"]), [r])]))
        ref = next(
            r for r in data.read("encoder") if int(r["frame"]) == frame and int(r["slot"]) == slot
        )
        self.assertEqual(results[0]["outcome"], ref["outcome"])
        self.assertLess(checks[0]["open_prob"], 0.5)
        self.assertGreaterEqual(checks[-1]["open_prob"], 0.5)
        for k in ("xy_mm", "yaw_deg"):
            self.assertAlmostEqual(results[0][k], float(ref[k]), delta=0.02)

    def test_routing_and_joint_feedback(self):
        routes = data.read("routing")
        self.assertEqual(len(routes), 512)
        for r in routes:
            w = [float(r["weight_" + a]) for a in "ABCD"]
            self.assertAlmostEqual(sum(w), 1.0, places=5)
            self.assertEqual(np.argmax(w), int(r["soft_top"]))
        checks = data.read("hard_checks")
        self.assertEqual(
            {(r["frame"], r["slot"]) for r in checks}, {(r["frame"], r["slot"]) for r in routes}
        )
        for r in checks:
            self.assertAlmostEqual(
                enc.opening(sim.pose(r, "error")), float(r["open_prob"]), delta=1e-4
            )
        hard = next(
            r
            for r in data.read("actions")
            if r["method"] == "hard" and r["frame"] == "459" and r["slot"] == "3"
        )
        results, log = enc.worker(("so101", [(int(hard["scene"]), [hard])]))
        self.assertEqual([r["method"] for r in results], ["hard_offset", "hard_encoder"])
        self.assertEqual([r["within"] for r in results], [0, 1])
        self.assertEqual(len(log), 2)

    def test_actions(self):
        actions = data.read("actions")
        self.assertEqual(len(actions), 3072)
        perturbed = {}
        for r in actions:
            seq = sim.unpack(r)
            self.assertLessEqual(len(seq), 3)
            for delta, prob in seq:
                self.assertTrue(np.isfinite(delta).all())
                self.assertTrue(0 <= prob <= 1)
            if r["method"] in ("feedback", "offset"):
                key = r["frame"], r["slot"]
                np.testing.assert_allclose(perturbed.setdefault(key, seq[0][0]), seq[0][0])
        self.assertEqual(len(perturbed), 512)
