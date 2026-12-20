"""Deployment regressions, including a real two-process Fast DDS round trip."""
from collections import Counter, defaultdict
import importlib.util
import json
import os
import subprocess
import sys
import unittest

import numpy as np

from deployment import (DOMAINS, METHODS, N, OUT, calibrated_cases, cases, configure, experiment, latency,
                        read, summarize)
from vision import clean, model, position


class TestDeployment(unittest.TestCase):
    def test_faults(self):
        scenarios = list(cases())
        self.assertEqual(len(scenarios), N*len(DOMAINS))
        m, base = model(), model()
        for case, domain, scene, p in scenarios[:len(DOMAINS)]:
            configure(m,base,p)
            self.assertAlmostEqual(m.body("part").mass[0], .020*p.mass_ratio)
            np.testing.assert_allclose(m.actuator_gainprm[:4,0],base.actuator_gainprm[:4,0]*p.gain_ratio)
            self.assertEqual(p.delay_ms%5,0)
            self.assertAlmostEqual(position(scene,1170+3*p.delay_ms//5,3*p.delay_ms//5),
                                   position(scene,1170))
        configure(m,base,scenarios[0][3])
        np.testing.assert_array_equal(m.body_mass,base.body_mass)
        np.testing.assert_array_equal(m.geom_friction,base.geom_friction)

    def test_scores_and_timing(self):
        runs, times = read("runs"), read("timing")
        for calculated,filename in [(summarize(runs),"scores"),(latency(times),"latency")]:
            for r, saved in zip(clean(list(calculated)),read(filename),strict=True):
                self.assertEqual({k: "" if v is None else str(v) for k,v in r.items()},saved)
        info = json.loads((OUT/"runtime.json").read_text())
        self.assertEqual(info["replies"],len(times))
        self.assertTrue({"scara_policy","scara_mujoco"} <= set(info["nodes"]))
        self.assertEqual(info["rmw"],"rmw_fastrtps_cpp")
        self.assertTrue(all(float(t["rtt_ms"]) >= float(t["policy_ms"]) >= 0 for t in times))

    def test_local_budgets(self):
        extra = list(calibrated_cases())
        self.assertEqual(len(extra),N*2)
        self.assertFalse({s for _,_,s,_ in cases()} & {t[2] for t,_ in extra})
        budgets = {(str(t[0]), t[1]):(t[3].delay_ms, probe) for t,probe in extra}
        runs = read("local_runs")
        for r in runs:
            self.assertEqual((int(r["delay_ms"]),int(r["probe_ms"])),budgets[r["case"],r["domain"]])
        for r, saved in zip(clean(list(summarize(runs, ("zero","p95")))), read("local_scores"),strict=True):
            self.assertEqual({k:"" if v is None else str(v) for k,v in r.items()},saved)

    def test_shared_states(self):
        by_case = defaultdict(dict)
        for r in read("runs"):
            by_case[r["case"],r["domain"]][r["method"]] = r
        counts = Counter((r["case"],r["domain"],r["stream"]) for r in read("timing"))
        for (case,domain), group in by_case.items():
            self.assertEqual(set(group),set(METHODS))
            self.assertEqual(len({group[k]["initial_error_mm"] for k in METHODS[:3]}),1)
            if group["ppo"]["delay_ms"] == "0":
                self.assertEqual(group["paced"],dict(group["ppo"], method="paced"))
            for method, r in group.items():
                delay = float(r["delay_ms"])/1000
                paced = method=="paced" and delay>0
                visits = counts[case,domain,"paced_rgb" if paced else "shared_rgb"]
                self.assertIn(visits,(2,3))
                self.assertAlmostEqual(float(r["last_rgb_s"]),4+(visits-1)*(.55+delay*paced))
                self.assertEqual(r["outcome"]=="reject",r["release_error_mm"]=="")
                if method != "paced" or paced:
                    self.assertEqual(counts[case,domain,method],int(r["probes"]))

    @unittest.skipUnless(importlib.util.find_spec("rclpy") and os.getenv("SCARA_ROS_TEST"),
                         "Run ./ros7.sh test for ROS integration")
    def test_remote_matches_in_process(self):
        import rclpy
        from std_msgs.msg import Float64MultiArray
        from ros_link import Link
        from ros_policy import touch_command, vision_command
        from contact import load_actor
        from hybrid import policies, frozen
        from vision import mj

        class Local:
            def __init__(self):
                self.net, self.table, self.actor = policies(["aug"])["aug"], frozen(), load_actor()
                self.timings = []
            def camera(self, rgb):
                return vision_command(rgb, self.net,self.table)
            def probe(self, values):
                return touch_command(values, self.actor)

        spec = next(s for s in cases() if s[:2]==(2,"combined"))
        m = model()
        configure(m,model(),spec[3])
        with subprocess.Popen([sys.executable, "ros_policy.py"]) as proc:
            try:
                rclpy.init()
                link = Link()
                link.wait_online()
                link.pending = (100,1)
                link.on_command(Float64MultiArray(data=[99.,1.,2.,1.,.1]))
                self.assertEqual(link.stale,1)
                self.assertIsNone(link.reply)
                with self.assertRaises(ValueError):
                    link.on_command(Float64MultiArray(data=[100.,1.,100.,1.,.1]))
                with mj.Renderer(m,480,640) as renderer:
                    via_ros, samples = experiment(m,renderer,spec,link)
                    local, _ = experiment(m,renderer,spec,Local())
                self.assertEqual({s["sensor"] for s in samples},{"rgb","probe"})
                for a,b in zip(via_ros,local,strict=True):
                    self.assertEqual(a["outcome"],b["outcome"])
                    self.assertEqual(a["moves"],b["moves"])
                    if a["release_error_mm"] is not None:
                        self.assertAlmostEqual(a["release_error_mm"],b["release_error_mm"],delta=.01)
                link.destroy_node()
            finally:
                proc.terminate()
                rclpy.try_shutdown()
