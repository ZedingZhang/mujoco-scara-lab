"""Check held-out pairings, RGB feedback, waypoint timing and week 16 scores."""

import csv
import importlib.util
import unittest
from collections import Counter, defaultdict, deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

import dual_rate as d
from dual_live import Schedule


def read(name):
    with (d.OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class TestDualRate(unittest.TestCase):
    def test_boards(self):
        labels = d.c.data.read("labels")
        counts = Counter()
        for frame, spec, first, second in d.cases():
            self.assertIn(spec[0], ("test", "shift"))
            self.assertNotEqual(first, second)
            layout, goals = d.c.data.scene(spec)
            shifted = goals + d.displacement(goals)
            self.assertTrue((shifted >= d.c.data.LOW).all() and (shifted <= d.c.data.HIGH).all())
            for color in (first, second):
                row = labels[4 * frame + color]
                self.assertEqual(row["robot"], "scara")
                self.assertEqual(row["instruction"], d.c.data.instruction(spec, color))
                self.assertEqual(int(row["slot"]), layout.index(color))
            counts[spec[0], first] += 1
        self.assertEqual(len(counts), 8)
        self.assertEqual(set(counts.values()), {8})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_registration(self):
        import torch

        reference = torch.zeros(48, 48, 3)
        reference[10:25, 15:30, 1] = 200
        fft = d.spectrum(reference)
        live = reference.roll((-1, 2), (0, 1))
        aligned, x, y, ok = d.register(reference, fft, live)
        self.assertTrue(ok)
        self.assertEqual((x, y), (2, -1))
        self.assertTrue(torch.equal(aligned, live))
        for bad in (torch.zeros_like(live), reference.roll(8, 1)):
            aligned, x, y, ok = d.register(reference, fft, bad, (2, -1))
            self.assertFalse(ok)
            self.assertTrue(torch.equal(aligned, live))
        history = deque(maxlen=1)
        jump = reference.roll(5, 1)
        for image, expected in [
            (jump, False),
            (torch.zeros_like(live), False),
            (jump, False),
            (jump, True),
        ]:
            _, x, y, ok = d.register(reference, fft, image, history=history)
            self.assertEqual(ok, expected)
        self.assertEqual((x, y), (5, 0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_initial_plan_matches_week15(self):
        import torch

        import continuous_model
        from chunk_model import model

        with torch.inference_mode(), np.load(d.c.data.OUT / "images.npz") as images:
            mlp = model("mlp", "cpu", weights=True)
            pipe = SimpleNamespace(
                profile=torch.tensor(d.c.PROFILE, dtype=torch.float32)[None, :, None],
                local=continuous_model.load(),
                actions=lambda name, x: mlp(x),
            )
            image = torch.from_numpy(images["rgb"][352])
            index = d.c.read("index")
            with np.load(d.c.OUT / "plans.npz") as plans:
                for i, row in enumerate(index[:4]):
                    estimate = d.plan(pipe, image, int(row["choice"]))
                    np.testing.assert_allclose(estimate, plans["path"][i], atol=0.002)

    def test_timing(self):
        self.assertEqual([d.progress(k) for k in range(6, 11)], [0, 0.25, 0.5, 0.75, 1])
        old = np.zeros((16, 3))
        new = np.ones_like(old)
        weights = np.array([d.command(old, new, k, True)[0] for k in range(16)])
        self.assertTrue((weights[:8] == 0).all())
        self.assertTrue((np.diff(weights[7:]) > 0).all())
        self.assertEqual(weights[-1], 1)

    def test_async(self):
        # Supply a controlled future so no wall clock or GPU is needed.
        pool = Mock()
        job = pool.submit.return_value = Future()
        schedule = Schedule(pool, lambda: 0, clock=lambda: 0, wait=lambda t: None)
        for k in range(6):
            self.assertIsNone(schedule(k))
        pool.submit.assert_not_called()
        for k in range(6, 9):
            self.assertIsNone(schedule(k))
        pool.submit.assert_called_once()
        job.set_result((0, 0.25))
        self.assertEqual(schedule(9), 0)
        self.assertEqual(schedule(10), 0)
        self.assertEqual(schedule.applied, 9)
        self.assertEqual(schedule.vlm_ms, 250)
        pool.submit.return_value = Future()
        late = Schedule(pool, lambda: 2, clock=lambda: 0, wait=lambda t: None)
        for k in range(10):
            self.assertIsNone(late(k))
        with self.assertRaises(TimeoutError):
            late(10)

    def test_replay(self):
        frame, spec, _, second = next(d.cases())
        layout, goals = d.c.data.scene(spec)
        m = d.cell.model("scara")
        shot = d.chunk_sim.sim.prepare(m, "scara", spec)
        old = shot.mocap_pos.copy()
        drift = d.displacement(goals)
        key = (str(frame), "both", "dual")

        def match(r):
            return (r["frame"], r["condition"], r["mode"]) == key

        samples = list(filter(match, read("ticks")))
        ref = next(filter(match, read("runs")))
        source = np.zeros((16, 3))

        def replay(branch, k):
            branch.d.mocap_pos[:, :2] = old[:, :2] + d.progress(k) * drift[:2] / 1000
            return d.chunk_sim.sim.pose(samples[k], "cmd")

        result, track = d.chunk_sim.execute(
            m, "scara", shot, spec, goals[layout.index(second)] + drift, source, update=replay
        )
        np.testing.assert_array_equal(shot.mocap_pos, old)
        self.assertFalse(source.any())
        self.assertEqual(track.shape, (17, 2))
        self.assertEqual(result["outcome"], ref["outcome"])
        for k in ("xy_mm", "yaw_deg", "jerk"):
            self.assertAlmostEqual(result[k], float(ref[k]), delta=0.02)

    def test_paired_results(self):
        decisions = defaultdict(list)
        for r in read("decisions"):
            decisions[r["frame"]].append(r)
        runs, ticks = read("runs"), read("ticks")
        self.assertEqual(len(decisions), 64)
        self.assertEqual(len(runs), 64 * 12)
        self.assertEqual(len(ticks), 16 * len(runs))
        groups = defaultdict(list)
        for t in ticks:
            groups[t["frame"], t["condition"], t["mode"]].append(t)
        self.assertEqual(len(groups), len(runs))
        for r in runs:
            frame, condition, mode = r["frame"], r["condition"], r["mode"]
            first, second = decisions[frame]
            switched = condition in ("switch", "both")
            self.assertEqual(r["target"], (second if switched else first)["slot"])
            samples = groups[frame, condition, mode]
            self.assertEqual([int(t["k"]) for t in samples], list(range(16)))
            for k, t in enumerate(samples):
                changed = switched and mode not in ("fast", "frozen") and k >= 8
                self.assertEqual(t["choice"], (second if changed else first)["choice"])
            self.assertEqual(r["choice"], samples[-1]["choice"])
        computed = d.p.vision.clean(d.summarize(runs, ticks))
        for row, ref in zip(computed, read("scores"), strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, ref)

    def test_live_logs(self):
        records = read("live")
        self.assertEqual(len(records), 8)
        ticks = read("live_ticks")
        for r in records:
            group = [t for t in ticks if t["frame"] == r["frame"]]
            if r["outcome"] == "timeout":
                self.assertEqual(r["within"], "0")
                self.assertFalse(group)
                continue
            self.assertEqual(len(group), 16)
            applied = int(r["applied_k"])
            self.assertTrue(d.EVENT <= applied <= 10)
            self.assertEqual(int(r["misses"]), sum(float(t["ready_ms"]) > 100 for t in group))
            for k, t in enumerate(group):
                self.assertEqual(t["choice"], r["first_choice" if k < applied else "choice"])

    def test_recovery_pairs(self):
        for before, after in zip(read("decisions"), read("recovery/decisions"), strict=True):
            for key in ("frame", "instruction", "choice", "slot"):
                self.assertEqual(before[key], after[key])
        runs, ticks = read("recovery/runs"), read("recovery/ticks")
        self.assertEqual(len(runs), 128)
        self.assertEqual(len(ticks), len(runs) * 16)
        scores = d.p.vision.clean(d.summarize(runs, ticks))
        for row, ref in zip(scores, read("recovery/scores"), strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, ref)

    def test_executed_destination(self):
        # Logging the new semantic choice alone cannot prove execution switched paths.
        for name in ("runs", "recovery/runs"):
            for row in read(name):
                xy = d.chunk_sim.sim.pose(row, "final")[:2]
                nearest = np.linalg.norm(d.c.ANCHORS[:, :2] - xy, axis=1).argmin()
                self.assertEqual(nearest, int(row["choice"]), row)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_translation_uses_revised_path(self):
        import torch

        frame, spec, first, second = next(d.cases())
        layout, goals = d.c.data.scene(spec)
        choices = [layout.index(first), layout.index(second)]
        paths = d.c.nominal(np.array(choices))
        m = d.cell.model("scara")
        shot = d.chunk_sim.sim.prepare(m, "scara", spec)
        with np.load(d.c.data.OUT / "images.npz") as images:
            reference = torch.from_numpy(images["rgb"][frame])
        with d.p.mj.Renderer(m, 320, 320) as renderer:
            result, samples = d.rollout(
                m,
                shot,
                renderer,
                spec,
                None,
                reference,
                choices,
                paths,
                goals[choices[1]],
                d.displacement(goals),
                "both",
                "translate",
                recovery=True,
            )
        last = samples[-1]
        mm_px = 2 * (365 - 18) * np.tan(np.deg2rad(16)) / 320
        offset = np.array([last["dx_px"], -last["dy_px"], 0]) * mm_px
        np.testing.assert_allclose(d.chunk_sim.sim.pose(last, "cmd"), paths[1, -1] + offset)
        np.testing.assert_allclose(
            d.chunk_sim.sim.pose(result, "final"),
            np.clip(paths[1, -1] + offset, d.c.data.LOW, d.c.data.HIGH),
        )


if __name__ == "__main__":
    unittest.main()
