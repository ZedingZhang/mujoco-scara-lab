"""Validate the recorded transitions, learned actor and matched control branches."""
import importlib.util
import json
import unittest
from collections import defaultdict

import numpy as np

from contact import ACTIONS, OUT, Contact, infer, load_actor, training_start
from residual_eval import METHODS, cases, read, scores, worker
from vision import DROP, clean, model


class ResidualTest(unittest.TestCase):
    def test_probes_and_clearance(self):
        m = model()
        state = training_start(m)
        initial = state.qpos.copy()
        for offset in (-4., 0., 4.):
            state.mocap_pos[0, 0] = DROP-offset/1000
            sim = Contact(m, state, 0.)
            left, right, _ = sim.probe()
            if offset:
                self.assertGreater((right-left)*np.sign(offset), 2.)
            else:
                self.assertLess(max(left, right), .5)
            self.assertEqual(sim.lift_move(-offset), -offset)
            self.assertGreater(sim.d.qpos[2], .027)
            self.assertLess(abs(sim.error()), .1)
            np.testing.assert_array_equal(initial, state.qpos)

    def test_selected_policy_and_mirror(self):
        for folder in [OUT, OUT/"611", OUT/"621"]:
            w = load_actor(folder)
            x = np.asarray([.8, .7, 1., -.8, .33, .5], dtype=np.float32)
            y = x.copy()
            y[[0,3,4]] *= -1
            np.testing.assert_allclose(infer(w,x),infer(w,y)[::-1],atol=1e-6)
            info = json.loads((folder/"training.json").read_text())
            self.assertEqual(info["actor_params"], sum(v.size for v in w.values()))
            prefix = "" if folder == OUT else folder.name+"/"
            dev = read(prefix+"dev")
            best = max(dev,key=lambda r:(int(r["within"]),int(r["ok"]),-float(r["mae_mm"])))
            self.assertEqual(info["best_update"], int(best["update"]))
            self.assertEqual(info["transitions"],sum(int(r["transitions"]) for r in read(prefix+"train")))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-cnn.txt")
    def test_sampler_matches_torch(self):
        from train_residual import networks, distribution
        import torch
        net, _ = networks()
        w = load_actor()
        net.load_state_dict({k:torch.from_numpy(v) for k,v in w.items()})
        x = np.random.default_rng(77).standard_normal((100,6)).astype(np.float32)
        expected = distribution(net,torch.tensor(x)).probs.detach().numpy()
        logits = np.stack([infer(w,r) for r in x])
        p = np.exp(logits-logits.max(1,keepdims=True))
        np.testing.assert_allclose(p/p.sum(1,keepdims=True),expected,atol=2e-6)

    def test_pairing_limits_and_scores(self):
        logs = defaultdict(list)
        for row in read("contacts"):
            key = row["case"], row["domain"], row["method"]
            logs[key].append(row)
            self.assertIn(float(row["request_mm"]), ACTIONS)
            self.assertLessEqual(abs(float(row["dx_mm"])),6.)
            if not int(row["active"]):
                self.assertEqual(float(row["request_mm"]),0.)
        for prefix, methods in [("", METHODS), ("seed_",("601","611","621"))]:
            runs = read(prefix+"runs")
            states = {}
            for r in runs:
                key = r["case"], r["domain"]
                shared = tuple(r[k] for k in ("occlusion","after_mm","rail_mu","noise_N",
                                                "visual_cmd_mm","initial_error_mm"))
                self.assertEqual(states.setdefault(key,shared),shared)
                self.assertEqual(r["release_error_mm"]=="",r["outcome"]=="reject")
                self.assertLessEqual(abs(float(r["final_cmd_mm"])),22.)
                if prefix:
                    continue
                steps = logs[key+(r["method"],)]
                self.assertEqual(len(steps),int(r["probes"]))
                self.assertLessEqual(len(steps),3)
                if steps:
                    self.assertEqual(steps[-1]["after_mm"],r["release_error_mm"])
                    self.assertEqual(steps[0]["before_mm"],r["initial_error_mm"])
                    for a,b in zip(steps,steps[1:]):
                        self.assertEqual(a["after_mm"],b["before_mm"])
                elif r["method"]!="hybrid":
                    self.assertEqual(r["outcome"],"reject")
            for row, saved in zip(clean(list(scores(runs,methods))),read(prefix+"scores"),strict=True):
                self.assertEqual({k:str(v) for k,v in row.items()},saved)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-cnn.txt")
    def test_closed_loop(self):
        spec = next(t for t in cases() if t[0][:2] == (18, "friction"))
        runs, logs = worker([spec])
        self.assertEqual(runs[0]["outcome"], "unseated")
        self.assertEqual(runs[-1]["outcome"], "ok")
        np.testing.assert_allclose([r["dx_mm"] for r in logs if r["method"]=="ppo"],
                                   [2,4,2], rtol=0, atol=1e-9)
        self.assertLess(abs(runs[-1]["release_error_mm"]),.5)
