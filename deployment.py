"""ROS 2 in the loop: paired MuJoCo trials with deterministic sim-time fault injection."""
import argparse
import copy
import csv
import json
import platform
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from time import perf_counter

import numpy as np

from contact import Contact, HORIZON
from demos import scenes
from hybrid import Camera
from study import save
from vision import ROOT, clean, mj, model, rollout

OUT = ROOT/"week7"
N = 36
DOMAINS = ("reference", "noise", "lag100", "lag260", "dynamics", "combined")
METHODS = ("hybrid", "adaptive", "ppo", "paced")


@dataclass(frozen=True)
class Faults:
    seed: int
    delay_ms: int = 0
    pixel_sd: float = 0.
    load_sd: float = .05
    z_sd: float = 0.
    mass_ratio: float = 1.
    gain_ratio: float = 1.
    rail_mu: float = .5


def cases(seed=701):
    for i, scene in enumerate(scenes(seed, N)):
        rng = np.random.default_rng([seed+1,i])
        scene = replace(scene, after=(-1 if i%2 else 1)*rng.uniform(1.1,9))
        base = Faults((seed+2)*1000+i)
        noise = replace(base, pixel_sd=10., load_sd=.35, z_sd=.12)
        dynamics = dict(mass_ratio=rng.uniform(.7,1.6), gain_ratio=rng.uniform(.75,1.2),
                        rail_mu=rng.uniform(.8,1.25))
        variants = [base, noise, replace(base, delay_ms=100), replace(base, delay_ms=260),
                    replace(base, **dynamics),
                    replace(noise, delay_ms=int(rng.integers(20,53))*5, **dynamics)]
        for name, params in zip(DOMAINS, variants, strict=True):
            yield i, name, scene, params


def configure(m, base, params):
    part = m.body("part").id
    m.body_mass[part] = base.body_mass[part]*params.mass_ratio
    m.body_inertia[part] = base.body_inertia[part]*params.mass_ratio
    m.actuator_gainprm[:4,0] = base.actuator_gainprm[:4,0]*params.gain_ratio
    m.actuator_biasprm[:4,1] = -m.actuator_gainprm[:4,0]
    m.actuator_biasprm[:4,2] = base.actuator_biasprm[:4,2]*np.sqrt(params.gain_ratio)
    rails = (m.geom_bodyid == m.body("slot").id) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
    m.geom_friction[rails,0] = params.rail_mu
    mj.mj_setConst(m, mj.MjData(m))


def close_loop(sim, method, params, link, probe_ms=None):
    """No ground truth is sent to the policy. Hold the probe during reply latency."""
    rng = np.random.default_rng([params.seed, 9])
    if probe_ms is None:
        probe_ms = params.delay_ms
    prev_diff = prev_dx = 0.
    moves = 0
    for stage in range(HORIZON):
        left, right, z = sim.probe()
        sample = np.array([left,right,z])+rng.standard_normal(3)*[params.load_sd,params.load_sd,params.z_sd]
        values = [int(method!="adaptive"), *sample, prev_diff, prev_dx, stage]
        request = link.probe(values)
        for _ in range(probe_ms//5):
            sim.step(sim.d.ctrl.copy())
        dx = sim.lift_move(request)
        if dx == 0:
            break
        moves += 1
        prev_diff, prev_dx = sample[0]-sample[1], dx
    error = sim.error()
    outcome = sim.release()
    return dict(outcome=outcome, release_error_mm=error, sim_s=float(sim.d.time),
                moves=moves, probes=stage+1, final_z_mm=float(sim.d.qpos[8]*1000))


def trial(m, renderer, task, link, paced=False, probe_ms=None):
    i, domain, scene, params = task
    camera = Camera(params.seed, noise=params.pixel_sd)
    stage = 0
    snapshot = []
    key = dict(case=i, domain=domain)
    start = len(link.timings)

    def hover(rgb):
        nonlocal stage
        reply = link.camera(camera.image(rgb, stage))
        stage += 1
        return reply

    original, log = rollout(m, renderer, scene, "servo", hover=hover, delay=params.delay_ms//5,
                            paced=paced, audit=True,
                            before_open=lambda d,x: snapshot.append((copy.copy(d), x)))
    timing = [dict(**key, stream="paced_rgb" if paced else "shared_rgb", stage=j+1, **r)
              for j,r in enumerate(link.timings[start:])]
    decision = log[-1]
    rows = []
    for method in (("paced",) if paced else METHODS[:3]):
        result = dict(outcome=original["outcome"], release_error_mm=original["release_error_mm"],
                      sim_s=original["sim_s"], moves=0, probes=0, final_z_mm=original["final_z_mm"])
        if snapshot and method != "hybrid":
            start = len(link.timings)
            result = close_loop(Contact(m, *snapshot[0]), method, params, link, probe_ms)
            timing += [dict(**key, stream=method, stage=j+1, **r)
                       for j,r in enumerate(link.timings[start:])]
        rows.append(dict(**key, method=method, **asdict(scene), **asdict(params),
                         last_rgb_s=decision["time_s"], vision_action=decision["action"],
                         last_est_mm=decision["residual_mm"], last_truth_mm=decision["truth_mm"],
                         visual_cmd_mm=original["final_cmd_mm"],
                         initial_error_mm=original["release_error_mm"], **result))
    return rows, timing


def experiment(m, renderer, task, link, probe_ms=None):
    rows, timing = trial(m, renderer, task, link, probe_ms=probe_ms)
    if task[3].delay_ms:
        paced, more = trial(m, renderer, task, link, True, probe_ms)
        rows.extend(paced)
        timing.extend(more)
    else:
        # No extra wait at zero delay: same schedule, reuse the exact PPO branch.
        rows.append(dict(rows[-1],method="paced"))
    return rows, timing


def read(name):
    with (OUT/(name+".csv")).open() as file:
        return list(csv.DictReader(file))


def summarize(rows, domains=DOMAINS):
    keys = {(int(r["case"]),r["domain"],r["method"]) for r in rows}
    if keys != {(i,d,p) for i in range(N) for d in domains for p in METHODS} or len(keys)!=len(rows):
        raise ValueError("Incomplete suite")
    for domain in (*domains, "all"):
        for method in METHODS:
            group = [r for r in rows if domain in ("all",r["domain"]) and r["method"]==method]
            c = Counter(r["outcome"] for r in group)
            err = np.abs([float(r["release_error_mm"]) for r in group if r["release_error_mm"]!=""])
            yield dict(domain=domain,method=method,n=len(group),ok=c["ok"],reject=c["reject"],
                       unseated=c["unseated"],slip=c["slip"],miss=c["miss"],
                       success_pct=100*c["ok"]/len(group),released=len(err),
                       within=int((err<=1).sum()),mae_mm=err.mean() if len(err) else None,
                       p95_mm=np.quantile(err,.95) if len(err) else None,
                       avg_s=np.mean([float(r["sim_s"]) for r in group]))


def latency(rows):
    for sensor in ("rgb","probe"):
        sample = [r for r in rows if r["sensor"]==sensor]
        rtt = np.array([float(r["rtt_ms"]) for r in sample])
        compute = np.array([float(r["policy_ms"]) for r in sample])
        for field, values in (("roundtrip",rtt),("callback",compute),("outside",rtt-compute)):
            yield dict(sensor=sensor,metric=field,n=len(values),p50=np.median(values),
                       p95=np.quantile(values,.95),p99=np.quantile(values,.99),peak=values.max())


def calibrated_cases():
    # Apply channel-specific P95 budgets, rounded up to the next servo tick.
    budgets = {r["sensor"]: int(np.ceil(float(r["p95"])/5))*5
               for r in read("latency") if r["metric"] == "roundtrip"}
    for i, domain, scene, params in cases(seed=704):
        if domain == "combined":
            yield (i, "zero", scene, replace(params,delay_ms=0)), 0
            yield (i, "p95", scene, replace(params,delay_ms=budgets["rgb"])), budgets["probe"]


def benchmark(node, index, domain, calibrated=False):
    from rclpy.utilities import get_rmw_implementation_identifier
    node.wait_online()
    for _ in range(5):
        node.camera(np.zeros((480,640,3),dtype=np.uint8))
        node.probe([1.,3.,-.1,23.,0.,0.,0.])
    node.timings.clear()
    base, m = model(), model()
    rows, telemetry = [], []
    started = perf_counter()
    with mj.Renderer(m,480,640) as renderer:
        jobs = calibrated_cases() if calibrated else ((task,None) for task in cases())
        for task, probe_ms in jobs:
            if index is not None and task[:2] != (index,domain):
                continue
            configure(m,base,task[3])
            group, samples = experiment(m,renderer,task,node,probe_ms)
            if calibrated:
                for row in group:
                    row["probe_ms"] = probe_ms
            rows.extend(group)
            telemetry.extend(samples)
            if index is not None:
                for row in clean(group+samples):
                    print(row)
                return
            if len(rows) % 96 == 0:
                print(len(rows), "strategy results", len(telemetry), "ROS replies", flush=True)
    if len(telemetry)!=len(node.timings):
        raise RuntimeError("Missing telemetry")
    info = dict(python=platform.python_version(),mujoco=mj.__version__,rclpy=version("ros-rclpy"),
                rmw=get_rmw_implementation_identifier(), fastdds=version("ros-fastrtps"),
                nodes=sorted(node.get_node_names()), topics=[(k,t) for k,t in node.get_topic_names_and_types()
                    if k.startswith("/scara_sim/")],seconds=round(perf_counter()-started,3),
                replies=len(telemetry),stale=node.stale)
    OUT.mkdir(exist_ok=True)
    prefix = "local_" if calibrated else ""
    domains = ("zero", "p95") if calibrated else DOMAINS
    save(OUT/(prefix+"runs.csv"),clean(rows))
    save(OUT/(prefix+"timing.csv"),clean(telemetry))
    save(OUT/(prefix+"scores.csv"),clean(list(summarize(read(prefix+"runs"),domains))))
    save(OUT/(prefix+"latency.csv"),clean(list(latency(read(prefix+"timing")))))
    (OUT/(prefix+"runtime.json")).write_text(json.dumps(info,indent=2)+"\n")
    print(info)


if __name__ == "__main__":
    import rclpy
    from ros_link import Link
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=int,choices=range(N))
    parser.add_argument("--domain",choices=DOMAINS,default="combined")
    parser.add_argument("--calibrated",action="store_true",help="use P95 from the main benchmark on new cases")
    args = parser.parse_args()
    if args.calibrated and args.case is not None:
        parser.error("--calibrated runs the entire extra suite")
    rclpy.init()
    node = Link()
    try:
        benchmark(node,args.case,args.domain,args.calibrated)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
