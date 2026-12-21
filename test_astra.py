"""Week 19. Interactive decisions, physical receipts and matched evaluations."""

import json
import unittest
from collections import defaultdict

import astra_report as report
import astra_session as session
import mission as task

ROOT = task.data.p.ROOT / "week19"


class TestSession(unittest.TestCase):
    def setUp(self):
        self.order = ("yellow", "red", "blue")
        self.request = session.packet(
            3,
            (0, self.order, "NNN", task.START),
            {"sha256": "abc", "policy": "flex", "scene": "wall", "spec": [1], "shifts": 2},
            None,
        )

    def test_observations_and_decoding(self):
        self.assertEqual(
            set(self.request),
            {
                "id",
                "step",
                "image",
                "sha256",
                "instruction",
                "order",
                "policy",
                "memory",
                "receipt",
                "board",
            },
        )
        answers = session.parse({"03": self.request}, "03 NNN YRBE BGRY")
        self.assertEqual(session.decode(answers["03"]), ("NNN", (*self.order, "end"), 3, None))
        q = {**self.request, "board": "BGRY"}
        updated = session.parse({"03": q}, "03 DFN RBE")["03"]
        self.assertEqual(session.decode(updated), ("DFN", ("red", "blue", "end"), 2, None))
        self.assertEqual(session.decode(session.parse({"03": q}, "03 DXN S")["03"])[2], None)
        # A well-formed but wrong action must reach the physical guard unchanged.
        self.assertEqual(session.decode(session.parse({"03": q}, "03 NNN GE")["03"])[2], 1)

    def test_invalid_input(self):
        for msg in (
            "",
            "03 NNN YE",
            "03 NNN YE BGRR",
            "03 DN YE BGRY",
            "03 NNN Q BGRY",
            "04 NNN YE BGRY",
            "03 NNN YE BGRY,03 NNN YE BGRY",
        ):
            with self.subTest(msg=msg), self.assertRaises(ValueError):
                session.parse({"03": self.request}, msg)

    def test_stale_replay(self):
        record = json.dumps({"requests": [self.request], "response": "03 NNN YRBE BGRY"})
        for change in ({"step": 1}, {"sha256": "def"}, {"receipt": ["yellow", "reject"]}):
            with self.assertRaises(ValueError):
                session.exchange([{**self.request, **change}], ROOT, iter([record]))
        with self.assertRaises(ValueError):
            session.exchange([self.request], ROOT, iter([]))
        with self.assertRaises(ValueError):
            session.exchange([self.request], ROOT, iter([record]), timed=True)
        with self.assertRaises(ValueError):
            session.exchange([self.request, self.request], ROOT, iter([record]), timed=True)


class TestExperiment(unittest.TestCase):
    def test_pairing_and_images(self):
        raw = json.loads((ROOT / "design.json").read_text())
        cases, images = session.load(ROOT)
        self.assertEqual(len(cases), 64)
        self.assertEqual(images.shape, (64, 320, 320, 3))
        self.assertEqual(len({c["sha256"] for c in cases}), len(cases))
        seen = set(task.data.specs())
        groups = defaultdict(list)
        for case, expected in zip(cases, session.design(raw["seed"]), strict=True):
            self.assertEqual(case, {**expected, "sha256": case["sha256"]})
            self.assertNotIn(tuple(case["spec"]), seen)
            groups[case["scene"], case["policy"], case["shifts"], case["spec"][0]].append(case)
        self.assertEqual(len(groups), len(session.CONDITIONS) * 2)
        for items in groups.values():
            self.assertEqual(sorted(c["seed"] % 4 for c in items), list(range(4)))
            self.assertEqual(sorted(c["spec"][2] for c in items), list(range(4)))

    def test_transcript(self):
        cases, _ = session.load(ROOT)
        frames = defaultdict(list)
        folder = ROOT / "astra"
        for e in report.read(folder, "events"):
            frames[int(e["frame"])].append(e)
        boards = [None] * len(cases)
        lines = list(session.transcript(folder))
        self.assertEqual(len(lines), max(map(len, frames.values())))
        for step, line in enumerate(lines):
            packets = []
            for i, case in enumerate(cases):
                log = frames[i]
                if len(log) <= step:
                    continue
                event = log[step]
                order = task.ORDERS[20 + case["seed"] % 4]
                memory = log[step - 1]["memory"] if step else task.INITIAL
                receipt = event["job"], event["event"]
                packets.append(session.packet(i, (step, order, memory, receipt), case, boards[i]))
            replies = session.exchange(packets, folder, iter([line]))
            for key, reply in replies.items():
                i = int(key)
                boards[i] = reply["board"]
                state, actions, slot, _ = session.decode(reply)
                event = frames[i][step]
                self.assertEqual((state, actions), (event["memory"], tuple(event["plan"].split())))
                if event["slot"]:
                    self.assertEqual(slot, int(event["slot"]))

    def test_physics_and_returns(self):
        for method in report.METHODS:
            folder = ROOT / method
            logs = defaultdict(list)
            ticks = defaultdict(list)
            for obs in report.read(folder, "ticks"):
                ticks[obs["frame"], obs["step"]].append(obs)
            for row in report.read(folder, "events"):
                sequence = logs[row["frame"]]
                self.assertEqual(int(row["step"]), len(sequence))
                self.assertFalse(row["ms"])
                if sequence:
                    prev = sequence[-1]
                    self.assertEqual(row["event"], prev["feedback"])
                    self.assertEqual(row["job"], "" if prev["action"] == "wait" else prev["action"])
                    if prev["transfer"].startswith("ask"):
                        self.assertEqual(row["hold_ms"], "200")
                        if prev["transfer"] == "ask_busy":
                            self.assertGreater(float(row["grip_z_mm"]), 60)
                if row["transfer"].startswith("ask"):
                    last = ticks[row["frame"], row["step"]][-1]
                    self.assertEqual(last["choice"], row["transfer"])
                    self.assertFalse(row["slot"])
                if row["transfer"] == "arrived":
                    ok = (
                        row["slot"] == row["truth"]
                        and row["outcome"] == "ok"
                        and row["within"] == "1"
                    )
                    self.assertEqual(row["feedback"], "ok" if ok else "reject")
                    if row["within"] == "1":
                        self.assertLessEqual(float(row["xy_mm"]), 1)
                        self.assertLessEqual(float(row["yaw_deg"]), 1)
                sequence.append(row)
            self.assertEqual(len(logs), 64)
            for item in report.read(folder, "orders"):
                passed = [e["action"] for e in logs[item["frame"]] if e["feedback"] == "ok"]
                self.assertEqual(passed, item["completed"].split())
                self.assertEqual(len(passed), len(set(passed)))
                self.assertEqual(item["success"] == "1", item["status"] == "complete")

    def test_measured_hold(self):
        import math

        folder = ROOT / "timed" / "astra"
        records = list(session.transcript(folder))
        events = report.read(folder, "events")
        for event, line in zip(events, records, strict=True):
            record = json.loads(line)
            answers = session.exchange(record["requests"], folder, iter([line]), timed=True)
            self.assertAlmostEqual(float(event["ms"]), answers["00"]["ms"], places=5)
            if event["event"] == "busy":
                self.assertEqual(5 * math.ceil(float(event["ms"]) / 5), int(event["hold_ms"]))
                self.assertGreater(float(event["grip_z_mm"]), 60)
        self.assertEqual([e["action"] for e in events], ["blue", "green", "red", "green", "end"])
        self.assertEqual(report.read(folder, "orders")[0]["success"], "1")

    def test_published_scores(self):
        metrics = report.summarize(ROOT)
        for name, rows in metrics.items():
            expected = report.read(ROOT, name)
            for row, ref in zip(rows, expected, strict=True):
                self.assertEqual({k: str(v) for k, v in row.items()}, ref)
        for total in (row for row in metrics["scores"] if row["condition"] == "all"):
            self.assertEqual((total["to_complete"], total["to_stop"]), (48, 16))
            self.assertLessEqual(total["correct_stop"], 16)
            self.assertLessEqual(total["complete"], 48)

    def test_matched_predictions(self):
        """Check scoring and baseline agreement on inputs reached in both runs."""
        matched = report.read(ROOT, "matched")
        indices = {(r["frame"], r["step"]): r for r in matched}
        actual = report.read(ROOT / "astra", "events")
        self.assertEqual(len(matched), len(actual))
        seen, history = {}, {}
        for e in report.read(ROOT / "joint", "events"):
            i = e["frame"]
            prior = history.get(i, task.INITIAL)
            key = i, prior, e["job"], e["event"]
            seen[key] = (e["memory"], e["plan"])
            history[i] = e["memory"]
        history.clear()
        overlaps = 0
        for e in actual:
            item = indices[e["frame"], e["step"]]
            self.assertEqual(item["prior"], history.get(e["frame"], task.INITIAL))
            history[e["frame"]] = e["memory"]
            self.assertEqual((item["astra_state"], item["astra_plan"]), (e["memory"], e["plan"]))
            self.assertEqual((item["job"], item["event"]), (e["job"], e["event"]))
            order = task.ORDERS[20 + int(e["seed"]) % 4]
            state, plan = task.teacher(order, e["policy"], item["prior"], (e["job"], e["event"]))
            self.assertEqual((item["ref_state"], item["ref_plan"]), (state, " ".join(plan)))
            key = e["frame"], item["prior"], e["job"], e["event"]
            if key in seen:
                self.assertEqual(seen[key], (item["smol_state"], item["smol_plan"]))
                overlaps += 1
        self.assertEqual(overlaps, 280)


if __name__ == "__main__":
    unittest.main()
