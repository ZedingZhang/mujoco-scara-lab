"""Geometry, contact-pair and reproducibility checks for the week-two experiment."""
import csv
from collections import Counter, defaultdict
import unittest

from arm import ROOT, fixture, trial
from asset_check import faults, inspect
from export_fixture import stl
from optimize import BASE, OUT, DESIGNS, MUS, UNSEEN, ranking


def read(name):
    with (OUT / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


class TestDesign(unittest.TestCase):
    def test_geometry_and_pairs(self):
        for f, k in DESIGNS:
            for rail_mu in MUS:
                m = fixture(f, k, rail_mu, .5, .25)
                issues, values = inspect(m, f, k, rail_mu, .5)
                self.assertEqual(issues, [], (f, k, rail_mu))
                self.assertEqual(values, dict(east=rail_mu, west=rail_mu,
                                              table=.5, pad_l=1.5, pad_r=1.5))
        with self.assertRaises(ValueError):
            fixture(4, 18, .5, .5, .25)
        with self.assertRaises(ValueError):
            fixture(4, 8, .1, .5, .25)

    def test_fault_injection(self):
        m = fixture(*BASE, .5, .5, .25)
        cases = list(faults(m))
        self.assertEqual(len({r["injected"] for r in cases}), 8)
        for r in cases:
            self.assertIn(r["injected"], r["detected"].split("|"))
        self.assertEqual(inspect(m, *BASE, .5, .5)[0], [])

    def test_screen_and_reference(self):
        results = read("screen")
        scores = ranking(results)
        self.assertEqual(len(results), 2331)
        self.assertEqual((scores[0]["flare_mm"], scores[0]["knee_mm"]), (6, 4))
        self.assertEqual(scores[0]["worst_ok"], 7)
        self.assertEqual(scores[0]["total_ok"], 33)
        with self.assertRaises(ValueError):
            ranking(results[:-1])
        reference = {(r["flare_mm"], r["offset_mm"]): r for r in results
                     if r["knee_mm"] == "8" and r["rail_mu"] == "0.5"}
        with (ROOT / "quarter.csv").open() as f:
            old = [r for r in csv.DictReader(f) if r["mode"] == "fixed"]
        self.assertEqual(len(old), 63)
        for r in old:
            row = reference[r["flare_mm"], r["offset_mm"]]
            self.assertEqual({k: row[k] for k in r}, r)

    def test_holdout(self):
        groups = defaultdict(dict)
        for r in read("validation"):
            key = float(r["offset_mm"]), float(r["rail_mu"]), int(r["release_z_mm"])
            self.assertIn(key[0], UNSEEN)
            col = int(r["flare_mm"]), int(r["knee_mm"]), float(r["dt_ms"])
            self.assertNotIn(col, groups[key])
            groups[key][col] = r["outcome"] == "ok"
        self.assertEqual(len(groups), 120)
        for pair in groups.values():
            for design in [BASE, (6, 4)]:
                self.assertEqual(pair[(*design, .25)], pair[(*design, .125)])
        change = Counter((r[(*BASE, .25)], r[6, 4, .25]) for r in groups.values())
        self.assertEqual(change, {(True, True): 48, (False, True): 18, (False, False): 54})

    def test_friction_reversal(self):
        data = read("friction")
        self.assertEqual(len(data), 360)
        for dims, mu, ok in [(BASE, .7, True), ((6, 4), .7, False), ((6, 4), .3, True)]:
            m = fixture(*dims, .7, mu, .25)
            self.assertEqual(inspect(m, *dims, .7, mu)[0], [])
            self.assertEqual(trial(m, 1.5, "fixed")["outcome"] == "ok", ok)
        for f, k, count in [(4, 8, 76), (6, 4, 94)]:
            group = [r for r in data if (int(r["flare_mm"]), int(r["knee_mm"])) == (f, k)]
            self.assertEqual(sum(r["outcome"] == "ok" for r in group), count)

    def test_rail_meshes(self):
        for dims in (BASE, (6, 4)):
            self.assertEqual(stl(*dims).count("facet normal"), 32)


if __name__ == "__main__":
    unittest.main()
