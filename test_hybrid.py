"""Independent checks for decision logic, paired observations and MuJoCo outcomes."""
import importlib.util
import unittest
from collections import defaultdict

import numpy as np
from PIL import Image

from hybrid import (METHODS, DOMAINS, ROLL_METHODS, ROLL_DOMAINS, N_CAL, N_TEST,
                    choose, deskew, frozen, mj, model, paired, policies, read, run_one,
                    scores, tasks)
from vision import clean


class HybridTest(unittest.TestCase):
    def test_routes(self):
        cal = frozen()
        row = dict(geo=1., cnn=1.4, geo_bin="compact", cnn_bin="stable", visible=.99)
        route, delta, score = choose(row, "hybrid", cal)
        self.assertEqual(route, "blend")
        self.assertTrue(1 < delta < 1.4 and score >= cal["threshold"])
        self.assertEqual(choose(dict(row, cnn=-4.), "hybrid", cal)[:2], ("geo", 1.))
        row["geo_bin"] = "wide"
        self.assertEqual(choose(row, "hybrid", cal)[:2], ("cnn", 1.4))
        row["cnn_bin"] = "tiny"
        self.assertEqual(choose(row, "hybrid", cal), ("wait", 0., 0.))
        self.assertEqual(choose(row, "fallback", cal)[0], "geo")

    def test_calibration(self):
        rows = read("cal_frames")
        cal = frozen()
        self.assertEqual(len(read("cal_runs")), N_CAL)
        for name in ("geo", "cnn"):
            for label, stats in cal[name].items():
                diff = [abs(float(r[name])-float(r["truth_mm"])) for r in rows
                        if r[name+"_bin"] == label]
                self.assertEqual(len(diff), stats["count"])
                good = sum(v <= 1 for v in diff)
                self.assertEqual(stats["confidence"], (good+1)/(len(diff)+2))
                self.assertAlmostEqual(stats["mae_mm"], np.mean(diff))
        cuts = [(int(r["used"]), float(r["threshold"])) for r in read("thresholds")
                if float(r["precision"]) >= .97]
        self.assertEqual(max(cuts)[1], cal["threshold"])

    def test_sensor_and_splits(self):
        calibration, main, extra = list(tasks(True)), list(tasks()), list(tasks(extra=True))
        self.assertTrue(all(t[3].roll == 0 for t in calibration))
        self.assertEqual(len({t[3].seed for t in calibration+main+extra}), N_CAL+2*N_TEST)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        camera = main[2][3]
        np.testing.assert_array_equal(camera.image(image, 0), camera.image(image, 0))
        self.assertFalse(np.array_equal(camera.image(image, 0), camera.image(image, 1)))
        self.assertIsNone(deskew(image)[1])
        image[70:135, 268:372] = (225, 95, 8)
        for angle in (-3, 2):
            test = Image.fromarray(image).rotate(angle, Image.Resampling.BILINEAR)
            self.assertAlmostEqual(deskew(np.asarray(test))[1], angle, delta=.1)

    def test_results(self):
        for prefix, domains, methods in [("", DOMAINS, METHODS), ("roll_", ROLL_DOMAINS, ROLL_METHODS)]:
            runs, logs = read(prefix+"runs"), read(prefix+"frames")
            states, seen = {}, defaultdict(list)
            for r in runs:
                state = tuple(r[k] for k in list(r)[3:list(r).index("final_cmd_mm")])
                self.assertEqual(states.setdefault((r["case"], r["domain"]), state), state)
                self.assertEqual(r["outcome"] == "reject", r["release_error_mm"] == "")
                if r["occlusion"] == "blocked":
                    self.assertEqual(r["outcome"], "reject")
            for f in logs:
                seen[f["case"], f["domain"], f["method"]].append(f)
                if f["action"] == "permit":
                    self.assertGreaterEqual(float(f["confidence"]), .5)
                    self.assertLessEqual(abs(float(f["residual_mm"])), 1.)
                if f["route"] == "wait":
                    self.assertIn(f["action"], ["retry", "reject"])
            for r in runs:
                log = seen[r["case"], r["domain"], r["method"]]
                self.assertEqual([float(f["time_s"]) for f in log], [4.,4.55,5.1][:len(log)])
                self.assertEqual(log[-1]["action"], "reject" if r["outcome"]=="reject" else "permit")
            expected = clean(list(scores(runs, logs, domains, methods)))
            for row, saved in zip(expected, read(prefix+"scores"), strict=True):
                self.assertEqual({k: str(v) for k,v in row.items()}, saved)
        self.assertEqual([{k:str(v) for k,v in r.items()} for r in clean(list(paired(read("runs"))))],
                         read("paired"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-cnn.txt")
    def test_distractor_replay(self):
        task = next(t for t in tasks() if t[:2] == (69, "mixed"))
        net, m = policies(["aug"])["aug"], model()
        with mj.Renderer(m, 480, 640) as renderer:
            result, log = run_one(m, renderer, task, net, "hybrid", frozen())
            self.assertEqual(log[0]["route"], "cnn")
            self.assertEqual(result["outcome"], "ok")
            self.assertLess(abs(result["release_error_mm"]), .1)
            baseline, trace = run_one(m, renderer, task, net, "warm")
            self.assertEqual(baseline["outcome"], "unseated")
            self.assertAlmostEqual(log[0]["truth_mm"], trace[0]["truth_mm"])
            self.assertAlmostEqual(log[0]["geo"], trace[0]["geo"], places=2)
