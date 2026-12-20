"""Planar IK, rotation convention, RGB-only sensing and paired score regressions."""

import unittest
from itertools import product

import numpy as np

import planar as p


class TestPlanar(unittest.TestCase):
    def test_rotated_envelope(self):
        m = p.model("scara")
        d = p.mj.MjData(m)
        p.place_slot(d, [3, -8, 90])
        d.qpos[6:8] = d.mocap_pos[0, :2]
        frame = p.rotation(-90)
        self.assertFalse(p.seated(d, frame))
        d.qpos[9:13] = d.mocap_quat[0]
        self.assertTrue(p.seated(d, frame))
        d.qpos[6] += 0.0012
        self.assertFalse(p.seated(d, frame))
        self.assertEqual(p.angle(-359), 1)

    def test_limits(self):
        for method, goal in zip(
            p.METHODS,
            ([0, 0, 0], [10, 0, 0], [10, -10, 0], [10, -10, 12], [10, -10, 12]),
            strict=True,
        ):
            np.testing.assert_array_equal(p.command(method, p.ZERO, [12, -22, 15]), goal)
        np.testing.assert_array_equal(p.command("servo", p.RANGE, [4, 4, 4]), p.RANGE)
        self.assertIsNone(p.estimate(np.zeros((480, 640, 3), np.uint8), 83))
        self.assertIsNone(p.command("servo", p.ZERO, None))

    def test_scara(self):
        self.check_robot("scara")

    @unittest.skipUnless((p.so.ASSETS / "so101.xml").exists(), "Fetch SO-101 assets first")
    def test_so101(self):
        self.check_robot("so101")

    def check_robot(self, robot):
        m = p.model(robot)
        self.assertEqual(m.neq, 0)
        self.assertAlmostEqual(m.body("part").mass[0], 0.02)
        d = p.mj.MjData(m)
        for x, y, yaw, z in product((-22, 22), (-20, 20), (-30, 30), (28, 83)):
            gap = p.so.JAW if robot == "so101" else 0.018
            q = p.joint_target(m, robot, [x, y, yaw], z, gap)
            d.qpos[:6] = q
            p.mj.mj_forward(m, d)
            left, right = d.geom("pad_l").xpos, d.geom("pad_r").xpos
            np.testing.assert_allclose(
                (left + right) / 2, [p.DROP + x * 0.001, p.arm.Y + y * 0.001, z * 0.001], atol=1e-7
            )
            np.testing.assert_allclose((right - left)[:2], p.rotation(yaw)[:, 0] * 0.036, atol=1e-7)
        d = p.pickup(m, robot)
        with p.mj.Renderer(m, 480, 640) as renderer:
            for pose in ([6, -5, 11], [-7, 4, -12]):
                p.place_slot(d, pose)
                rgb = p.capture(m, d, renderer)
                diff = p.estimate(rgb, 83)
                dx, dy, _, yaw = p.errors(d, pose)
                np.testing.assert_allclose(diff[:2], [-dx, -dy], atol=0.35)
                self.assertAlmostEqual(abs(diff[2]), yaw, delta=0.5)
                rgb[:, :, 1] = 0
                self.assertIsNone(p.estimate(rgb, 83))

    def test_scores(self):
        runs = p.read("runs")
        for row, saved in zip(p.vision.clean(list(p.summarize(runs))), p.read("scores"), strict=True):
            self.assertEqual({k: "" if v is None else str(v) for k, v in row.items()}, saved)
        paired = {}
        for r in runs:
            key = r["robot"], r["case"], r["domain"]
            paired.setdefault(key, {})[r["method"]] = r
            if r["outcome"] == "reject":
                self.assertEqual(r["xy_mm"], "")
            else:
                self.assertAlmostEqual(
                    np.hypot(float(r["dx_mm"]), float(r["dy_mm"])), float(r["xy_mm"]), delta=2e-6
                )
        for group in paired.values():
            for metric in ("before_xy_mm", "before_yaw_deg"):
                self.assertEqual(group["pose"][metric], group["servo"][metric])
            for metric in ("high_x", "high_y", "high_yaw", "initial_yaw", "drift_y"):
                self.assertEqual(len({r[metric] for r in group.values()}), 1)

    def test_yaw_sweep(self):
        rows = p.read("yaw")
        self.assertEqual(len(rows), 300)
        keys = {(r["robot"], float(r["mu"]), int(float(r["initial_yaw"])), r["method"]) for r in rows}
        self.assertEqual(
            keys, set(product(p.ROBOTS, (0.5, 1.15), range(-36, 37, 3), ("xy", "pose", "servo")))
        )

    def test_heldout_uses_new_scenes(self):
        rows = p.read("heldout")
        self.assertEqual(len(rows), 144)
        for robot in p.ROBOTS:
            for i in range(24):
                matched = {
                    r["method"]: r for r in rows if r["robot"] == robot and int(r["case"]) == 100 + i
                }
                self.assertEqual(set(matched), {"pose", "servo", "retry"})
                a, b = matched["servo"], matched["retry"]
                for key in ("high_x", "low_y", "low_yaw", "before_xy_mm", "before_yaw_deg"):
                    self.assertEqual(a[key], b[key])
                self.assertTrue(abs(float(a["low_yaw"])) >= 12)
                self.assertTrue(b["extra_yaw"])
                self.assertLessEqual(abs(float(b["command_yaw"])), 30)
                spec = p.heldout(i)
                self.assertAlmostEqual(float(a["initial_yaw"]), spec[1][2], delta=1e-6)

    def test_replay(self):
        actual = p.worker(("scara", [6], "combined"))
        saved = [
            r
            for r in p.read("runs")
            if (r["robot"], r["domain"], r["case"]) == ("scara", "combined", "6")
        ]
        for a, b in zip(actual, saved, strict=True):
            self.assertEqual(a["outcome"], b["outcome"])
            for k in ("xy_mm", "yaw_deg"):
                self.assertAlmostEqual(a[k], float(b[k]), delta=0.02)
