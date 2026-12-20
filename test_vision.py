"""Closed-loop controls, real rendered observations and paired experiment checks."""
import csv
import unittest
from collections import Counter, defaultdict

import numpy as np

from vision import OUT, POLICIES, mj, model, scenarios, rollout, decide, position


class TestVision(unittest.TestCase):
    def test_controller_limits_and_common_bias(self):
        self.assertEqual(decide("relative", 0, 1., 7., 2.), (6., "adjust"))
        self.assertEqual(decide("relative", 0, 1., 13., 8.), (6., "adjust"))
        self.assertEqual(decide("refresh", 0, 1., 7., 2.), (7., "adjust"))
        self.assertEqual(decide("servo", 0, 0., 15., -3.), (10., "adjust"))
        self.assertEqual(decide("servo", 0, 0., None, 1.), (0., "retry"))
        self.assertEqual(decide("servo", 1, 0., 0., None), (0., "reject"))
        self.assertEqual(decide("servo", 2, 0., 1.01, 0.), (0., "reject"))
        self.assertEqual(decide("servo", 2, 0., 1., 0.), (0., "permit"))

    def test_feedback_and_occlusion(self):
        cases = list(scenarios())
        m = model()
        with mj.Renderer(m, 480, 640) as sensor:
            result, log = rollout(m, sensor, cases[85][1], "guarded")
            self.assertEqual(result["outcome"], "ok")
            self.assertLess(abs(result["release_error_mm"]), .2)
            self.assertLess(log[1]["green_px"], log[0]["green_px"])
            self.assertAlmostEqual(log[1]["target_mm"]-log[0]["target_mm"], 10)
            self.assertGreater(log[2]["target_mm"]-log[1]["target_mm"], 3)
            result, log = rollout(m, sensor, cases[90][1], "guarded")
            self.assertEqual(log[1]["action"], "retry")
            self.assertEqual(log[1]["green_px"], 0)
            self.assertEqual(result["outcome"], "ok")
            result, log = rollout(m, sensor, cases[91][1], "guarded")
            self.assertEqual(result["outcome"], "reject")
            self.assertIsNone(result["release_error_mm"])
            self.assertGreater(result["final_z_mm"], 60)

    def test_post_descent_recovery(self):
        scene = list(scenarios())[181][1]
        self.assertAlmostEqual(position(scene, 1170)-position(scene, 1020), -8.)
        m = model()
        with mj.Renderer(m, 480, 640) as sensor:
            first, _ = rollout(m, sensor, scene, "servo")
            path = []
            second, log = rollout(m, sensor, scene, "guarded",
                                  record=lambda t, q, slot: path.append((t, q, slot)))
        self.assertEqual(first["outcome"], "unseated")
        self.assertEqual(second["outcome"], "ok")
        self.assertAlmostEqual(second["sim_s"]-first["sim_s"], 2.05)
        self.assertEqual([r["action"] for r in log[-4:]], ["lift", "adjust", "permit", "release"])
        self.assertTrue(all(q[8] > .06 for t, q, _ in path if 6.6 < t < 7.15))
        self.assertGreater(np.ptp([slot[0, 0] for _, _, slot in path]), .007)

    def test_paired_data(self):
        with (OUT/"runs.csv").open() as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(runs), len(list(scenarios()))*len(POLICIES))
        by_case = defaultdict(list)
        for row in runs:
            by_case[row["case"]].append(row)
        self.assertEqual(len(by_case), 288)
        for group in by_case.values():
            self.assertEqual({r["policy"] for r in group}, set(POLICIES))
            self.assertEqual(len({tuple(r[k] for k in ("start", "early", "late", "bias",
                                                        "occlusion", "after", "scale"))
                                  for r in group}), 1)
        held = [r for r in runs if r["suite"] == "holdout"]
        for p, ok in zip(POLICIES, [17, 14, 6, 10, 12, 42]):
            self.assertEqual(sum(r["policy"] == p and r["outcome"] == "ok" for r in held), ok)
        self.assertEqual(sum(r["policy"] == "guarded" and r["outcome"] == "reject" for r in held), 6)
        for p, ok in zip(POLICIES, [60, 64, 34, 54, 123, 123]):
            counts = Counter(r["outcome"] for r in runs if r["policy"] == p and r["suite"] == "grid")
            self.assertEqual(counts["ok"], ok)
            self.assertEqual(sum(counts.values()), 180)
        stress = [r for r in runs if r["suite"] == "stress" and float(r["after"])]
        self.assertEqual(sum(r["policy"]=="guarded" and r["outcome"]=="ok" for r in stress), 40)
        self.assertEqual(sum(r["policy"]=="servo" and r["outcome"]=="ok" for r in stress), 0)


if __name__ == "__main__":
    unittest.main()
