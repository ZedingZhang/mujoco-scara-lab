"""Regression tests for the simulated task, run with MUJOCO_GL=egl."""
import unittest

import mujoco as mj
import numpy as np

from arm import build, ik, trial, trajectory, Y, DROP, OPEN


class TestArm(unittest.TestCase):
    def test_reach_and_limits(self):
        m = build(4)
        d = mj.MjData(m)
        for x in (-.115, 0., .105, .125):
            d.qpos[:6] = ik(x, .08, OPEN)
            mj.mj_forward(m, d)
            np.testing.assert_allclose(d.body("wrist").xpos, (x, Y, .08), atol=1e-9)
            np.testing.assert_allclose(d.body("wrist").xmat.reshape((3, 3)), np.eye(3), atol=1e-9)
        for x in (DROP-.014, DROP+.014):
            actions = np.array([a for _, a in trajectory(x)])
            self.assertTrue((actions >= m.jnt_range[:6, 0]).all())
            self.assertTrue((actions <= m.jnt_range[:6, 1]).all())

    def test_grasp_and_release(self):
        m = build(4)
        self.assertEqual(m.neq, 0)
        self.assertEqual(m.jnt_type[-1], mj.mjtJoint.mjJNT_FREE)
        contacts = {}
        def observe(m, d, tick):
            if tick in (480, 1200):
                ids = {int(i) for pair in d.contact.geom for i in pair}
                contacts[tick] = {m.geom(i).name for i in ids}
        self.assertEqual(trial(m, 0, "fixed", frame=observe)["outcome"], "ok")
        self.assertTrue({"pad_l","pad_r","workpiece"} <= contacts[480])
        self.assertFalse({"pad_l","pad_r"} & contacts[1200])
        self.assertEqual(trial(m, 6, "fixed")["outcome"], "unseated")
        # A gripper which passes through the part must fail the task.
        for pad in ("pad_l", "pad_r"):
            m.geom(pad).contype[0] = m.geom(pad).conaffinity[0] = 0
        self.assertEqual(trial(m, 0, "fixed")["outcome"], "miss")

    def test_rgb(self):
        m = build(4)
        with mj.Renderer(m, 480, 640) as sensor:
            for offset in (-10, 6, 10):
                row = trial(m, offset, "rgb", sensor)
                self.assertLess(abs(row["aim_error_mm"]), .25)
                self.assertEqual(row["outcome"], "ok")
            m.geom('fiducial').rgba[3] = 0
            with self.assertRaisesRegex(ValueError, "not visible"):
                trial(m, 6, "rgb", sensor)


if __name__ == "__main__":
    unittest.main()
