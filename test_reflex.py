"""Week 18. Check sensory interventions, arm contacts and VLA to VLM handoffs."""

import csv
import importlib.util
import unittest
from collections import defaultdict

import numpy as np

import reflex as r
import reflex_eval as ev
import reflex_live as live
import reflex_sim as sim

TORCH = importlib.util.find_spec("torch") is not None


def read(name):
    with (r.OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


class TestReflex(unittest.TestCase):
    @unittest.skipUnless(TORCH, "requires torch")
    def test_policy_inputs(self):
        from reflex_train import examples

        net = r.load()
        x, s, y = examples(1803, 8192)
        acc = (net(x, s).argmax(1) == y).float().mean().item()
        selected = min(read("training"), key=lambda t: float(t["val_loss"]))
        self.assertAlmostEqual(acc, float(selected["val_accuracy"]), places=5)

        def infer(old, skill=1, jaw=1.5, attempt=0):
            policy = r.Reflex(net)
            rgb = np.zeros((r.CAMERA, r.CAMERA, 3), dtype=np.uint8)
            enc = np.array([-90, 0, 0, jaw])
            for offset in (old, 0):
                rgb.fill(0)
                rgb[40:150, 85 + offset : 107 + offset] = [255, 0, 255]
                action, _ = policy.infer(rgb, enc, skill, attempt)
            return action

        self.assertEqual(infer(-8), "south")
        self.assertEqual(infer(8), "north")
        self.assertEqual(infer(0, 1), "north")
        self.assertEqual(infer(0, 2), "south")
        self.assertEqual(infer(0, 0, -1.5), "retry")
        self.assertEqual(infer(0, 0, -1.5, 1), "ask_reject")
        self.assertEqual(infer(0, 0), "straight")

    @unittest.skipUnless(TORCH, "requires torch")
    def test_physical_replay(self):
        m = sim.model()
        net = r.load()
        with sim.mj.Renderer(m, r.CAMERA, r.CAMERA) as camera:
            for scene, mode, brake, expected in [
                ("combined", "full", False, "arrived"),
                ("cross", "single", False, "contact"),
                ("wall", "full", False, "ask_busy"),
                ("persistent", "full", False, "ask_reject"),
                ("cross", "full", True, "arrived"),
            ]:
                a = sim.Transfer(m, camera, net, scene, 0, 1, mode)
                if brake:
                    a.cfg["onset"] = 12
                original = a.d
                status = a.grasp()
                if status == "carry":
                    status = a.carry(brake=brake)
                self.assertEqual(status, expected)
                self.assertIs(original, a.d)
                if expected == "arrived":
                    self.assertTrue(a.score(status)["delivered"])
                if scene == "combined":
                    self.assertTrue(a.missed)
                    self.assertEqual(a.retries, 1)
                    self.assertLess(a.log[0]["jaw_mm"], 16)
                    self.assertGreater(a.log[1]["jaw_mm"], 17)
                if brake:
                    self.assertGreater(len(a.log), sim.K + 1)

    def test_primary_tables(self):
        rows, ticks = read("runs"), read("ticks")
        self.assertEqual(
            [(int(x["seed"]), x["scene"], int(x["instruction"]), x["mode"]) for x in rows],
            list(ev.cases()),
        )
        scores = sim.p.vision.clean(ev.summarize(rows, ticks))
        for row, ref in zip(scores, read("scores"), strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, ref)
        for row in rows:
            if row["status"].startswith("ask"):
                self.assertEqual(row["delivered"], "0")
            if row["contact"] == "1":
                self.assertEqual(row["status"], "contact")
            if row["delivered"] == "1":
                self.assertEqual(row["held"], "1")
                self.assertLessEqual(float(row["error_mm"]), 2)

    def test_stress_pairing(self):
        for prefix in ("", "holdout/"):
            pairs = list(zip(read(prefix + "stress"), read(prefix + "brake"), strict=True))
            self.assertEqual(len(pairs), 48)
            for before, after in pairs:
                for key in ("seed", "onset", "first_x"):
                    self.assertEqual(before[key], after[key])
                if prefix:
                    self.assertGreaterEqual(int(before["seed"]), 20)
                    for key in ("speed", "crossing"):
                        self.assertEqual(before[key], after[key])
                self.assertEqual(before["pauses"], "0")
                self.assertTrue(0 <= int(after["pauses"]) <= 8)

    def test_live_feedback(self):
        by_order = defaultdict(list)

        def key(row):
            return int(row["frame"]), int(row["seed"]), row["scene"], row["policy"]

        ticks = defaultdict(list)
        for row in read("live_ticks"):
            ticks[key(row), row["step"]].append(row)
        for row in read("events"):
            by_order[key(row)].append(row)
        self.assertEqual(set(by_order), set(live.jobs()))
        orders = read("orders")
        self.assertEqual(len(orders), len(by_order))
        for order in orders:
            events = by_order[key(order)]
            asks = 0
            for j, event in enumerate(events):
                if j:
                    self.assertEqual(event["event"], events[j - 1]["feedback"])
                if event["transfer"].startswith("ask"):
                    asks += 1
                    obs = ticks[key(order), event["step"]][-1]
                    self.assertEqual(obs["choice"], event["transfer"])
                    self.assertFalse(event["slot"])
                    reply = events[j + 1]
                    self.assertGreaterEqual(float(reply["hold_ms"]), float(reply["ms"]))
                    if event["transfer"] == "ask_busy":
                        self.assertGreater(float(reply["grip_z_mm"]), 60)
                        expected = (
                            "wait" if order["policy"] == "strict" else order["order"].split()[2]
                        )
                        self.assertEqual(reply["action"], expected)
                if event["feedback"] == "ok":
                    self.assertEqual(event["slot"], event["truth"])
                    self.assertEqual((event["outcome"], event["within"]), ("ok", "1"))
            self.assertEqual(int(order["requests"]), asks)
            if order["scene"] == "late":
                self.assertGreater(len(ticks[key(order), "1"]), sim.K + 1)
            if order["scene"] == "combined":
                self.assertEqual((order["retries"], asks), ("1", 0))
            if order["scene"] == "persistent":
                self.assertEqual((order["status"], order["success"]), ("stop", "0"))
                self.assertEqual(events[-1]["action"], "stop")
            else:
                self.assertEqual(order["success"], "1")


if __name__ == "__main__":
    unittest.main()
