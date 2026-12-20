"""Week 12 regression: DAgger lineage, feedback budgets, pairing and replay."""

import hashlib
import importlib.util
import json
import unittest

import numpy as np

import active as ac
import active_collect as collect
import active_eval as ev
from active_report import summarize

TORCH = importlib.util.find_spec("torch") is not None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestActive(unittest.TestCase):
    def test_aggregation(self):
        cases = set()
        for j in (1, 2):
            info = json.loads((ac.OUT / f"train{j}.json").read_text())
            self.assertEqual(info["base_sha256"], digest(ac.BASE))
            self.assertEqual(
                info["datasets"], [digest(ac.OUT / f"round{k}.csv") for k in range(1, j + 1)]
            )
            self.assertEqual(info["sha256"], digest(ac.OUT / f"ensemble{j}.npz"))
            rows = ac.read(f"round{j}")
            self.assertEqual(
                [(r["robot"], int(r["case"]), int(r["stage"])) for r in rows],
                [
                    (robot, i, s)
                    for robot in ac.p.ROBOTS
                    for i in range(collect.COUNT)
                    for s in (1, 2)
                ],
            )
            self.assertEqual(info["labels"], j * len(rows))
            x = np.array([[float(r[k]) for k in ac.FEATURES] for r in rows])
            learner = np.array([[float(r["learner_" + k]) for k in ("x", "y", "yaw")] for r in rows])
            np.testing.assert_allclose(
                learner, x[:, :3] if j == 1 else ac.predict(x, 1).mean(0), atol=0.0001
            )
            for i in range(collect.COUNT):
                pose = tuple(collect.scenario(j, i)[1])
                self.assertNotIn(pose, cases)
                cases.add(pose)
        for i in (*ev.MAIN, *ev.EXTRA, *ev.TEST, *ev.HARD):
            self.assertNotIn(tuple(next(ev.scenarios(i))[1]), cases)
        self.assertFalse(set(ev.grid(False)[0]) & set(ev.grid(True)[0]))

    def test_uncertainty(self):
        rows = ac.read("round2")
        x = np.array([[float(r[k]) for k in ac.FEATURES] for r in rows[:3]])
        pred = ac.predict(x, 2)
        self.assertEqual(pred.shape, (5, 3, 3))
        mean, sd = ev.fuse(x, "active")
        np.testing.assert_allclose(mean, np.median(pred.mean(0), axis=0))
        np.testing.assert_allclose(sd, pred.std((0, 1)))
        self.assertTrue(ev.uncertain([0.27, 0.27, 0]))
        self.assertFalse(ev.uncertain([0, 0, 0.3]))
        self.assertTrue(ev.continue_after("active", np.zeros(3), np.ones(3), False))
        self.assertFalse(ev.continue_after("motion", np.zeros(3), np.ones(3), False))

    def test_results(self):
        for final in (False, True):
            for name, table in summarize(final).items():
                saved = ac.read(name)
                self.assertEqual(len(saved), len(table))
                for expected, actual in zip(table, saved, strict=True):
                    for k, v in expected.items():
                        if isinstance(v, (float, np.floating)):
                            self.assertAlmostEqual(float(actual[k]), v, places=5)
                        else:
                            self.assertEqual(actual[k], "" if v is None else str(v))
            for row in ac.read(ev.grid(final)[2] + "checks"):
                n = int(row["frames"])
                method = row["method"]
                if method in ("active", "guard"):
                    self.assertEqual(n, 3 + 2 * int(row["flagged"]))
                elif method in ("burst", "fixed", "motion"):
                    self.assertEqual(n, 3)
                else:
                    self.assertEqual(n, 1)
            for row in ac.read(ev.grid(final)[2] + "runs"):
                self.assertAlmostEqual(
                    float(row["xy_mm"]),
                    np.hypot(float(row["dx_mm"]), float(row["dy_mm"])),
                    delta=2e-6,
                )
                self.assertTrue(1 <= int(row["checks"]) <= 3)
                if row["method"] == "fixed":
                    self.assertEqual(int(row["checks"]), 3)

    @unittest.skipUnless(TORCH, "requires torch")
    def test_replay(self):
        robot, i, domain = "so101", 1518, "clean"
        saved = {
            r["method"]: r
            for r in ac.read("test_runs")
            if r["robot"] == robot and int(r["case"]) == i and r["domain"] == domain
        }
        rows, _ = ev.worker((robot, i, domain, ("joint", "dagger", "active", "guard")))
        for row in rows:
            ref = saved[row["method"]]
            self.assertEqual(row["outcome"], ref["outcome"])
            for k in ("frames", "moves", "checks"):
                self.assertEqual(row[k], int(ref[k]))
            for k in ("xy_mm", "yaw_deg"):
                self.assertAlmostEqual(row[k], float(ref[k]), delta=0.02)
        self.assertEqual(rows[-1]["checks"], 2)
