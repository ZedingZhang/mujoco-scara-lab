"""Checks for the week-one data and snapshot replay procedure."""
import csv
import unittest

import numpy as np

from arm import build
from study import OUT, events, flipped_cases, replay, require_match, simulate


class TestStudy(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(set(flipped_cases()), {
            (4, "fixed", -5), (4, "fixed", -4), (4, "fixed", 4),
            (4, "fixed", 5), (4, "bias", -5),
        })

    def test_replay_and_isolation(self):
        m = build(4, 1.)
        initial_friction = m.geom_friction.copy()
        original, saved = simulate(m, "fixed", -5, 28, True)
        trace = []
        result = replay(m, *saved[0], 0, 1., trace=trace)
        require_match(result, original)
        self.assertEqual(len(trace), 350)
        self.assertGreater(trace[0]["pads_N"], 0)
        event = events(trace)
        self.assertLess(event["pads_off_ms"], event["first_rail_ms"])
        self.assertLess(event["first_rail_ms"], event["first_table_ms"])
        self.assertIsNone(event["below_8_ms"])
        q = saved[200][0].qpos.copy()
        self.assertEqual(replay(m, *saved[200], 200, 1., .3)["outcome"], "ok")
        self.assertEqual(replay(m, *saved[200], 200, .25)["outcome"], "unseated")
        np.testing.assert_array_equal(saved[200][0].qpos, q)
        np.testing.assert_array_equal(m.geom_friction, initial_friction)
        self.assertEqual(m.opt.timestep, .001)

    def test_reported_counts(self):
        def data(name):
            with (OUT / (name+".csv")).open() as f:
                return list(csv.DictReader(f))

        runs, branches, contacts = map(data, ("runs", "branches", "events"))
        self.assertEqual([len(runs), len(branches), len(contacts)], [55, 150, 15])
        for r in contacts:
            self.assertEqual(bool(r["below_8_ms"]), r["outcome"] == "ok")
            rail = float(r["end_east_N"]) + float(r["end_west_N"])
            self.assertEqual(rail > 0, r["outcome"] == "unseated")
            self.assertGreater(float(r["end_table_N"]), 0)
        for z, counts in [(26, [3, 3, 3]), (28, [0, 1, 5, 5, 5]), (30, [1, 1, 1])]:
            for dt, count in zip([1., .5, .25, .125, .0625], counts):
                group = [r for r in runs if int(r["release_z_cmd_mm"]) == z
                         and float(r["dt_ms"]) == dt]
                self.assertEqual(len(group), 5)
                self.assertEqual(sum(r["outcome"] == "ok" for r in group), count)
        for at, dt, mu, count in [(75, .25, .5, 3), (140, .25, .5, 3), (200, .25, .5, 0),
                                  (200, 1., .3, 5), (200, 1., .7, 0)]:
            group = [r for r in branches if float(r["dt_ms"]) == 1 and int(r["fork_ms"]) == at
                     and float(r["new_dt_ms"]) == dt and float(r["mu"]) == mu]
            self.assertEqual(len(group), 5)
            self.assertEqual(sum(r["outcome"] == "ok" for r in group), count)


if __name__ == "__main__":
    unittest.main()
