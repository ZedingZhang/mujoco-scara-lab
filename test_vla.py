"""Check layout separation, language ablations, adapter lineage and MuJoCo execution."""

import importlib.util
import json
import unittest
from collections import Counter, defaultdict

import numpy as np

import vla_cell as c
from vla_physics import prepare, read

VLM = all(importlib.util.find_spec(x) is not None for x in ("torch", "transformers", "peft"))


class TestVLA(unittest.TestCase):
    def test_data(self):
        rows = read("labels")
        with np.load(c.OUT / "images.npz") as f:
            self.assertEqual(f["rgb"].shape, (200, 320, 320, 3))
        self.assertEqual(len(rows), 1984)
        layouts = defaultdict(set)
        grouped = defaultdict(list)
        for row in rows:
            split = row["split"]
            layouts[split].add(row["layout"])
            if split in ("train", "val"):
                self.assertEqual(row["robot"], "scara")
            color = row["layout"].split()[int(row["target"])]
            self.assertEqual(row["instruction"], c.TEMPLATES[int(row["template"])].format(color))
            grouped[row["frame"], row["template"]].append(int(row["target"]))
        self.assertTrue(all(sorted(t) == list(range(4)) for t in grouped.values()))
        self.assertEqual(layouts["layout"], layouts["stress"])
        self.assertEqual([len(layouts[k]) for k in ("train", "val", "layout")], [16, 4, 4])
        self.assertEqual(len(set.union(*layouts.values())), 24)

    def test_scoring(self):
        physics = {(r["robot"], r["scene"], r["action"]): int(r["seated"]) for r in read("physics")}
        self.assertEqual(len(physics), 384)
        for prefix, key, n in [
            ("predictions", "method", 5760),
            ("language", "model", 3072),
            ("bilingual", "model", 5376),
        ]:
            rows = read(prefix)
            self.assertEqual(len(rows), n)
            hits = Counter()
            count = Counter()
            for r in rows:
                self.assertEqual(int(r["correct"]), int(r["action"] == r["target"]))
                self.assertEqual(
                    int(r["success"]),
                    int(r["correct"]) * physics[r["robot"], r["scene"], r["action"]],
                )
                group = (r[key], r["robot"], r.get("kind", "all"))
                count[group] += 1
                hits[group] += int(r["correct"])
            scores = read("scores" if key == "method" else prefix + "_scores")
            for r in scores:
                if key == "method" and r["condition"] != "all":
                    continue
                group = (r[key], r["robot"], r.get("kind", "all"))
                self.assertEqual(int(r["n"]), count[group])
                self.assertEqual(int(r["correct"]), hits[group])
                if r[key] in ("blind", "silent"):
                    self.assertEqual(4 * hits[group], count[group])

    def test_saved_models(self):
        for name in ("adapter", "contrast", "bilingual"):
            folder = c.OUT / name
            config = json.loads((folder / "adapter_config.json").read_text())
            self.assertEqual(config["r"], 8)
            self.assertEqual(set(config["target_modules"]), {"q_proj", "v_proj"})
            self.assertTrue((folder / "adapter_model.safetensors").stat().st_size > 1000000)
            prefix = "" if name == "adapter" else name + "_"
            report = json.loads((c.OUT / (prefix + "runtime.json")).read_text())
            best = min(read(prefix + "training"), key=lambda r: float(r["val_loss"]))
            self.assertEqual(report["selected"], int(best["epoch"]))

    def test_contact(self):
        r = next(r for r in read("labels") if r["frame"] == "152")
        spec = list(c.scenes())[int(r["scene"])]
        m = c.model(r["robot"])
        shot = prepare(m, r["robot"], spec)
        ref = next(
            row
            for row in read("physics")
            if row["robot"] == r["robot"] and row["scene"] == r["scene"] and row["action"] == "2"
        )
        run = c.execute(m, r["robot"], shot, spec, 2)
        self.assertEqual(run["seated"], int(ref["seated"]))
        self.assertAlmostEqual(run["error_mm"], float(ref["error_mm"]), delta=0.02)
        with self.assertRaises(ValueError):
            c.execute(m, r["robot"], shot, spec, 4)

    @unittest.skipUnless(VLM, "requires VLA extras")
    def test_saved_predictions(self):
        from vla_eval import score
        from vla_language import pairs

        computed = score(read("predictions"))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in computed], read("scores"))
        for b in (True, False):
            training, test = pairs(b)
            self.assertFalse({r["frame"] for r in training} & {r["frame"] for r in test})
            self.assertFalse(
                {r["instruction"] for r in training}
                & {r["instruction"] for r in test if r["kind"] != "single"}
            )

    @unittest.skipUnless(VLM, "requires VLA extras")
    def test_gpu_replay(self):
        import torch

        import vla_model as vm

        if not torch.cuda.is_available() or not (vm.DEFAULT / "model.safetensors").is_file():
            self.skipTest("requires preloaded base and CUDA")
        processor, net = vm.load(adapter=True)
        rgb = np.load(c.OUT / "images.npz")["rgb"][152]
        rows = [
            r
            for r in read("predictions")
            if r["frame"] == "152" and r["method"] == "lora" and r["template"] == "0"
        ]
        with torch.no_grad():
            img = vm.encode(processor, net, [rgb])
            ids, mask = vm.tokens(processor, [r["instruction"] for r in rows])
            h = vm.forward(net, img.repeat(4, 1, 1), ids, mask)
            observed = (h @ vm.vocabulary(processor, net).T).argmax(1).tolist()
            self.assertEqual(observed, [int(r["action"]) for r in rows])
            self.assertEqual(sorted(observed), list(range(4)))
