"""Check week-11 samples, frozen parameters, paired rollouts and metrics."""

import hashlib
import importlib.util
import json
import unittest

import numpy as np

import adapt_data as ad
import adapt_eval as ae

TORCH = importlib.util.find_spec("torch") is not None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestAdapt(unittest.TestCase):
    def test_demos(self):
        run = json.loads((ad.OUT / "runtime.json").read_text())
        self.assertEqual(run["base_sha256"], digest(ad.BASE))
        self.assertEqual(run["so101_sha256"], digest(ad.OUT / "so101.npz"))
        self.assertEqual(run["scara_sha256"], digest(ad.demos.OUT / "demos.npz"))
        with np.load(ad.OUT / "so101.npz") as f:
            x = f["rgb"]
        labels = ad.read("labels")
        self.assertEqual(x.shape, (1200, 112, 112, 3))
        self.assertEqual(len(labels), len(x))
        seen = set()
        for i, r in enumerate(labels):
            pool, index = divmod(i // 2, ad.COUNT)
            self.assertEqual(
                tuple(int(r[k]) for k in ("frame", "episode", "stage", "pool", "index")),
                (i, i // 2, i % 2, ad.POOLS[pool], index),
            )
            if not i % 2:
                pose = tuple(ad.episode(i // 2)[0])
                self.assertNotIn(pose, seen)
                seen.add(pose)
        self.assertFalse(set(ae.CASES) & set(ae.FRESH))
        for i in (*ae.CASES, *ae.FRESH):
            for _, pose, _, _ in ae.bench.scenarios(i):
                self.assertNotIn(tuple(pose), seen)

    @unittest.skipUnless(TORCH, "requires torch")
    def test_nested_budgets(self):
        import adapt_train as tr

        labels = ad.read("labels")
        for seed in ad.POOLS:
            for budget in ad.BUDGETS:
                rows = labels[tr.subset(seed, budget)]
                self.assertEqual(
                    [(int(r["pool"]), int(r["index"]), int(r["stage"])) for r in rows],
                    [(seed, i, s) for i in range(budget) for s in range(2)],
                )

    def test_checkpoints(self):
        weights = ad.read("weights")
        remaining = set(ad.policies()) - {("zero", 0, 0)}
        with np.load(ad.BASE) as base:
            for row in weights:
                spec = row["method"], int(row["budget"]), int(row["pool"])
                remaining.remove(spec)
                path = ad.OUT / "weights" / (ad.key(*spec) + ".npz")
                self.assertEqual(row["sha256"], digest(path))
                with np.load(path) as params:
                    self.assertEqual(set(base.files), set(params.files))
                    self.assertFalse(np.array_equal(params["head.1.weight"], base["head.1.weight"]))
                    changed = any(
                        not np.array_equal(params[k], base[k])
                        for k in params
                        if k.startswith("encoder.")
                    )
                    self.assertEqual(changed, spec[0] != "frozen")
        self.assertFalse(remaining)

    def test_pairing_and_scores(self):
        for heldout in (False, True):
            prefix = "heldout_" if heldout else ""
            runs = ad.read(prefix + "runs")
            self.assertEqual(len(runs), 960 if heldout else 3552)
            scenes = {}
            fields = [k for k in runs[0] if k.startswith(("initial_", "drift_", "image_"))] + [
                "roll_deg",
                "noise",
                "mu",
                "green",
            ]
            for r in runs:
                key = (r["case"], r["domain"])
                scene = tuple(r[k] for k in fields)
                self.assertEqual(scenes.setdefault(key, scene), scene)
                self.assertAlmostEqual(
                    float(r["xy_mm"]), np.hypot(float(r["dx_mm"]), float(r["dy_mm"])), delta=2e-6
                )
                if heldout:
                    self.assertEqual(
                        (float(r["mu"]), float(r["green"])),
                        (1.15, 0.54 if r["domain"] == "combined" else 0.35),
                    )
            for name, calculated in zip(
                ("scores", "by_pool"), ae.summary(runs, heldout), strict=True
            ):
                saved = ad.read(prefix + name)
                self.assertEqual(
                    saved,
                    [{k: str(v) for k, v in r.items()} for r in ae.bench.p.vision.clean(calculated)],
                )
            if heldout:
                self.assertEqual(
                    ad.read("color_pairs"),
                    [{k: str(v) for k, v in row.items()} for row in ae.paired_effects(runs)],
                )
            with self.assertRaises(ValueError):
                ae.summary(runs[:-1], heldout)
            with self.assertRaises(ValueError):
                ae.summary(runs + [runs[0]], heldout)

    @unittest.skipUnless(TORCH, "requires torch")
    def test_replay(self):
        specs = tuple(s for s in ad.policies() if s[0] == "zero" or s[1:] == (50, 1101))
        saved = {
            (r["method"], int(r["budget"]), int(r["pool"])): r
            for r in ad.read("runs")
            if r["robot"] == "scara" and r["domain"] == "clean" and r["case"] == "1100"
        }
        for spec, r in zip(specs, ae.worker(("scara", 1100, "clean", specs)), strict=True):
            self.assertEqual(r["outcome"], saved[spec]["outcome"])
            for k in ("xy_mm", "yaw_deg"):
                self.assertAlmostEqual(r[k], float(saved[spec][k]), delta=0.02)
