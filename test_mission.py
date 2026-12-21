"""Week 17. Verify isolation, feedback, learned memory and physical dispatch boundaries."""

import importlib.util
import unittest
from collections import Counter, defaultdict

import numpy as np

import mission as task
import mission_eval as ev
from mission_motion import assignment


class TestMission(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(set(task.ORDERS)), 24)
        for orders, size in [(task.ORDERS[:16], 640), (task.ORDERS[16:20], 160)]:
            self.assertEqual(
                sum(len(list(task.examples(o, p))) for o in orders for p in task.POLICIES), size
            )
        frames = set()
        for frame, order, affected in task.cases():
            frames.add(frame)
            self.assertIn(order, task.ORDERS[20:])
            self.assertIn(affected, range(3))
            self.assertIn(list(task.data.specs())[frame][0], ("test", "shift"))
        self.assertEqual(len(frames), 16)

    def test_order_contract(self):
        order = ("red", "blue", "green")
        for policy, first in [("strict", "wait"), ("flex", "green")]:
            state, plan = task.teacher(order, policy, "DNN", ("blue", "busy"))
            self.assertEqual((state, plan[0]), ("DBN", first))
        self.assertEqual(
            task.teacher(order, "flex", "DBN", ("green", "ok")), ("DND", ("blue", "end"))
        )
        self.assertEqual(task.teacher(order, "flex", "DFD", ("blue", "reject")), ("DXD", ("stop",)))

    def test_no_teacher_override(self):
        order = task.ORDERS[20]

        def fail(frame, color, scenario, binding):
            return 0, 0, {"outcome": "ok", "within": 0}

        gen = ev.episode(352, order, 0, "strict", "clean", "vlm", fail)
        next(gen)
        # Send a wrong order and memory deliberately. The next query must reflect both.
        _, question = gen.send(("NDN", (order[2], "end")))
        self.assertEqual(question, task.prompt(order, "strict", "NDN", (order[2], "reject")))
        gen.send(("NNN", (order[2], "end")))
        with self.assertRaises(StopIteration) as done:
            gen.send(("NNN", (order[2], "end")))
        result, _ = done.exception.value
        self.assertEqual(
            (result["attempts"], result["status"], result["protocol"]), (2, "exhausted", 0)
        )

    def test_trials(self):
        rows = ev.read("motion")
        self.assertEqual(len(rows), 192)
        self.assertEqual(len(ev.read("ticks")), 16 * len(rows))
        groups = defaultdict(list)
        for r in ev.read("grounding"):
            groups[r["frame"]].append(r)
        for group in groups.values():
            scores = np.array([[float(x[k]) for k in "ABCD"] for x in group])
            np.testing.assert_array_equal(scores.argmax(1), [int(x["slot"]) for x in group])
            self.assertEqual(assignment(scores), tuple(int(x["joint"]) for x in group))
        for row in rows:
            xy = np.array([float(row[k]) for k in ("final_x", "final_y")])
            nearest = np.linalg.norm(task.data.cell.ACTIONS[:, :2] - xy, axis=1).argmin()
            self.assertEqual(int(row["slot"]), nearest)
            if row["scenario"] == "late":
                self.assertEqual(row["within"], "0")

    def test_orders(self):
        runs = ev.read("orders")
        self.assertEqual(len(runs), 800)
        results = list(ev.summarize(runs))
        for row, ref in zip(results, ev.read("scores"), strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, ref)
        by_order = defaultdict(list)

        def key(row):
            return tuple(row[k] for k in ("frame", "policy", "fault", "method"))

        for event in ev.read("events"):
            by_order[key(event)].append(event)
        self.assertEqual(len(by_order), len(runs))
        replay = ev.Replay(task.OUT)
        for result in runs:
            events = by_order[key(result)]
            self.assertEqual(len(events), int(result["steps"]))
            rejected = Counter()
            completed = set()
            for j, row in enumerate(events):
                self.assertEqual(int(row["step"]), j)
                if j and result["method"] not in ("no_memory", "fixed"):
                    self.assertEqual(row["prior"], events[j - 1]["memory"])
                if result["method"] == "no_memory":
                    self.assertEqual(row["prior"], task.INITIAL)
                if not row["slot"]:
                    continue
                action = row["action"]
                self.assertNotIn(action, completed)
                self.assertLess(rejected[action], 2)
                slot, truth, trial = replay(
                    int(row["frame"]), action, row["scenario"], row["binding"]
                )
                self.assertEqual((slot, truth), (int(row["slot"]), int(row["truth"])))
                success = slot == truth and trial["within"] == "1" and trial["outcome"] == "ok"
                self.assertEqual(row["feedback"], "ok" if success else "reject")
                if success:
                    completed.add(action)
                else:
                    rejected[action] += 1
            if result["proper_stop"] == "1":
                self.assertEqual(result["success"], "0")
                self.assertIn(2, rejected.values())
            if result["success"] == "1":
                self.assertEqual(len(completed), 3)
                self.assertEqual(result["status"], "end")

    def test_live(self):
        rows = ev.read("live")
        expected = {
            "clean": ["red", "yellow", "blue", "end"],
            "busy": ["red", "yellow", "blue", "yellow", "end"],
            "reject": ["red", "yellow", "yellow", "blue", "end"],
            "persistent": ["red", "yellow", "yellow", "stop"],
        }
        for fault, actions in expected.items():
            group = [r for r in rows if r["fault"] == fault]
            self.assertEqual([r["action"] for r in group], actions)
            self.assertTrue(all(r["memory"] == r["expected_memory"] for r in group))
        ticks = ev.read("live_ticks")
        self.assertEqual(len(ticks), 16 * sum(bool(r["slot"]) for r in rows))

    @unittest.skipUnless(importlib.util.find_spec("peft"), "requires VLM environment")
    def test_learned_planner(self):
        import torch

        import vla_model as vm

        if not torch.cuda.is_available() or not (vm.DEFAULT / "model.safetensors").exists():
            self.skipTest("requires local SmolVLM and CUDA")
        from mission_model import Inference

        images = np.load(task.data.OUT / "images.npz")["rgb"]
        planner = Inference([352], images)
        order = task.ORDERS[20]
        items = [
            ("strict", "DNN", ("yellow", "busy")),
            ("flex", "DNN", ("yellow", "busy")),
            ("flex", "DNN", ("yellow", "reject")),
            ("flex", "DFN", ("yellow", "reject")),
            ("flex", "DND", ("yellow", "ok")),
        ]
        queries = [(352, task.prompt(order, *item)) for item in items]
        planner.fill(queries)
        for item, q in zip(items, queries, strict=True):
            self.assertEqual(planner(*q), task.teacher(order, *item))


if __name__ == "__main__":
    unittest.main()
