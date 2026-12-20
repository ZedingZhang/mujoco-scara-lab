"""Regression checks for the paired runs and the SO-101 joint interface."""

import json
import unittest

import numpy as np

import so101 as so
from transfer import N, cases, encode, grasp, read, scores, tcp_height
from vision import DROP, clean, mj


class TransferData(unittest.TestCase):
    def test_pairing(self):
        runs = read("runs")
        self.assertEqual(len(runs), 7 * N)
        for i, scene in cases():
            sample = [r for r in runs if int(r["case"]) == i]
            for r in sample:
                np.testing.assert_allclose(
                    [float(r[k]) for k in ("early", "late", "after")],
                    [scene.early, scene.late, scene.after],
                    atol=1e-6,
                )
            for robot in ("scara", "so101"):
                self.assertEqual(
                    len({r["initial_error_mm"] for r in sample if r["robot"] == robot}), 1
                )
        for new, saved in zip(clean(list(scores(runs))), read("scores"), strict=True):
            self.assertEqual({k: "" if v is None else str(v) for k, v in new.items()}, saved)

    def test_camera_and_probes(self):
        baseline = {r["case"]: r for r in read("runs") if r["method"] == "recheck"}
        camera = read("camera")
        self.assertEqual(len(camera), 4 * N)
        for row in camera:
            if row["mode"] == "control":
                self.assertEqual(row["release_error_mm"], baseline[row["case"]]["release_error_mm"])
            if row["mode"] == "blocked":
                self.assertEqual((row["outcome"], row["release_error_mm"]), ("reject", ""))
        probes = read("probes")
        self.assertEqual(
            len(probes), sum(int(r["probes"]) for r in read("runs") if r["robot"] == "so101")
        )
        for row in probes:
            loads = np.array([float(row[k]) for k in ("left_N", "right_N")])
            np.testing.assert_allclose(
                encode(loads, row["method"]), [float(row[k]) for k in ("input_l", "input_r")]
            )
            self.assertLessEqual(max(abs(loads)), float(row["peak_N"]) + 1e-6)

    def test_joint_audit(self):
        info = json.loads((so.OUT / "dryrun.json").read_text())
        r = next(
            r
            for r in read("runs")
            if int(r["case"]) == info["case"] and r["method"] == info["method"]
        )
        self.assertEqual(info["outcome"], r["outcome"])
        self.assertAlmostEqual(info["release_error_mm"], float(r["release_error_mm"]))
        samples = read("joints")
        self.assertEqual(len(samples), info["verified_pairs"])
        self.assertEqual(info["stale"], 0)
        for tick, row in enumerate(samples, 1):
            self.assertAlmostEqual(float(row["sim_s"]), tick * so.DT)
            for prefix in ("cmd_", "enc_"):
                q = np.array([float(row[prefix + name]) for name in so.JOINTS])
                np.testing.assert_allclose(q, so.TICK * np.rint(q / so.TICK), atol=1e-6)


@unittest.skipUnless((so.ASSETS / "so101.xml").exists(), "Fetch model with .venv/bin/python so101.py")
class TransferModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = so.model()

    def test_kinematics(self):
        d = mj.MjData(self.m)
        for x in (so.PICK, DROP - 0.022, DROP, DROP + 0.022):
            for z in (0.0065, 0.0225, 0.028, 0.083):
                d.qpos[:6] = so.ik(x, z, so.JAW)
                mj.mj_forward(self.m, d)
                np.testing.assert_allclose(d.site("tcp").xpos, [x, -0.04, z], atol=1e-7)
                np.testing.assert_allclose(
                    d.geom("pad_r").xpos - d.geom("pad_l").xpos, [0.036, 0, 0], atol=1e-7
                )
                q = so.checked(self.m, d.qpos[:6])
                self.assertAlmostEqual(tcp_height(self.m, q), z * 1000, delta=0.65)

    def test_invalid_commands(self):
        for v in [np.nan, np.inf, 4.0]:
            with self.assertRaises(ValueError):
                so.checked(self.m, [v] * 6)
        with self.assertRaises(ValueError):
            so.checked(self.m, [0.05] * 6, np.zeros(6))

    def test_free_grasp(self):
        self.assertEqual(self.m.neq, 0)
        a = grasp(self.m)
        self.assertGreater(a.d.qpos[8], 0.08)
        self.assertLess(grasp(self.m, ticks=2, require=False).d.qpos[8], 0.01)
