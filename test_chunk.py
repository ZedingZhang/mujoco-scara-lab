"""Week 15. Validate data boundaries, neural predictions, physical replay and paired scores."""

import importlib.util
import unittest

import numpy as np

import chunk_data as c
import chunk_report as report
import chunk_sim as sim


class TestChunk(unittest.TestCase):
    def test_experts(self):
        x, y = c.demonstrations()
        self.assertEqual(y.shape, (2560, 16, 3))
        with np.load(c.OUT / "experts.npz") as f:
            np.testing.assert_array_equal(x, f["condition"])
            np.testing.assert_array_equal(y, f["residual"])
        np.testing.assert_allclose(y[:, -1], x[:, 4:])
        np.testing.assert_allclose(x[::2], x[1::2])
        np.testing.assert_allclose((y[1::2, 7, 0] - y[::2, 7, 0]) * c.SCALE, 8, atol=1e-5)
        self.assertEqual(
            {r["robot"] for r in c.data.read("labels") if r["split"] == "train"}, {"scara"}
        )

    def test_paired(self):
        rows, x, b, g = c.evaluation(("test", "shift"))
        self.assertEqual(len(rows), 512)
        self.assertEqual([r["scene"] for r in rows[:256]], [r["scene"] for r in rows[256:]])
        np.testing.assert_allclose(x[:, 4:] * c.SCALE + b[:, -1], g, atol=1e-5)
        self.assertTrue(
            any(int(r["slot"]) != choice for r, choice in zip(rows, x[:, :4].argmax(1), strict=True))
        )
        plans = np.load(c.OUT / "plans.npz")["path"]
        self.assertEqual(plans.shape, (2560, 16, 3))
        np.testing.assert_array_equal(plans[1024:1536, -1], plans[-512:, -1])
        self.assertGreater(np.abs(plans[1024:1536] - plans[-512:]).max(), 0.01)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_heads(self):
        import torch

        from chunk_model import model
        from chunk_predict import smooth

        _, x, b, _ = c.evaluation(("test", "shift"))
        with torch.inference_mode(), np.load(c.OUT / "plans.npz") as f:
            z = torch.from_numpy(f["noise"][:8])
            query = torch.from_numpy(x[:8])
            flow = model("flow", "cpu", True)
            sample = flow(query, z)
            self.assertFalse(torch.allclose(sample, flow(query, -z)))
            for j, actions in enumerate(
                [
                    model("mlp", "cpu", True)(query),
                    model("act", "cpu", True)(query),
                    sample,
                    flow(query, z, steps=2),
                    smooth(sample),
                ]
            ):
                np.testing.assert_allclose(
                    actions.numpy() * c.SCALE + b[:8], f["path"][j * 512 : j * 512 + 8], atol=0.002
                )

    def test_transport(self):
        t = np.arange(17) * c.DT
        self.assertAlmostEqual(sim.jerk(np.stack([t**3, t**2], 1)), 6.0)
        robot = "so101"
        m = c.data.cell.model(robot)
        spec = list(c.data.specs())[409]
        shot = sim.sim.prepare(m, robot, spec)
        source = c.read("runs")
        plans = np.load(c.OUT / "plans.npz")["path"]
        for i in (486, 998, 1510):
            row = source[i]
            self.assertEqual(row["scene"], "409")
            result, track = sim.execute(
                m, robot, shot, spec, c.data.scene(spec)[1][int(row["slot"])], plans[i]
            )
            self.assertEqual(result["outcome"], row["outcome"])
            self.assertEqual(track.shape, (17, 2))
            for k in ("xy_mm", "yaw_deg", "jerk"):
                self.assertAlmostEqual(result[k], float(row[k]), delta=0.02)

    def test_preprocessing(self):
        rows = c.read("joint")
        self.assertEqual(len(rows), 96)
        for name in c.METHODS:
            for robot in c.data.p.ROBOTS:
                matched = [r for r in rows if r["method"] == name and r["robot"] == robot]
                self.assertEqual(len(matched), 16)
                for r in matched:
                    self.assertLessEqual(float(r["max_delta"]), 1e-5)
                    self.assertGreater(min(float(r[k]) for k in ("original_ms", "joint_ms")), 0)

    def test_report(self):
        for name, items in zip(
            ("scores", "effects", "diversity"), (*report.summarize(), report.diversity()), strict=True
        ):
            for row, ref in zip(items, c.read(name), strict=True):
                for k, v in row.items():
                    self.assertEqual(str(v), ref[k])
        timings = c.read("timings")
        for r in c.read("latency"):
            arr = [
                float(e["ms"])
                for e in timings
                if e["scope"] == r["scope"]
                and e["method"] == r["method"]
                and r["robot"] in ("all", e["robot"])
            ]
            self.assertEqual(len(arr), int(r["n"]))
            for k in [50, 95]:
                self.assertAlmostEqual(np.percentile(arr, k), float(r[f"p{k}_ms"]), places=5)
