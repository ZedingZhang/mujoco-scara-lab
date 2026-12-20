"""Reproduce the five timestep flips and fork controlled MuJoCo rollouts."""
import copy
import csv
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from arm import ROOT, build, settled, trajectory, trial

OUT = ROOT / "week1"
FILES = ("baseline.csv", "fine.csv", "quarter.csv")
STEPS = (1., .5, .25)
FORKS = (75, 140, 200)  # ms from the first open command
RELEASE_TICK = 950
LOAD_EPS = 1e-7  # N


def flipped_cases():
    """Pair by configuration, independently of CSV row order."""
    runs = {}
    for filename, dt in zip(FILES, STEPS):
        with (ROOT / filename).open() as f:
            for r in csv.DictReader(f):
                key = (int(r["flare_mm"]), r["mode"], int(r["offset_mm"]))
                group = runs.setdefault(key, {})
                if dt in group or float(r["dt_ms"]) != dt:
                    raise ValueError(f"Invalid or duplicate run in {filename}: {key}")
                group[dt] = r
    if len(runs) != 189 or any(len(group) != 3 for group in runs.values()):
        raise ValueError("Expected 189 matched triples")
    return {k: g for k, g in runs.items() if len({r["outcome"] for r in g.values()}) > 1}


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pose(d):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, d.qpos[9:13])
    # Signed angle of the workpiece's local +X axis projected onto world XZ.
    return dict(x_mm=1000*(d.qpos[6]-d.mocap_pos[0, 0]), z_mm=1000*d.qpos[8],
                # World height of the higher of the two bottom edge midpoints.
                high_edge_mm=1000*d.qpos[8] + 15*abs(rot[6]) - 6*rot[8],
                angle_deg=math.degrees(math.atan2(rot[6], rot[0])),
                vx_mm_s=1000*d.qvel[6], vz_mm_s=1000*d.qvel[8],
                omega_y_rad_s=d.qvel[10])


def loads(m, d):
    """Sum compressive normal force magnitudes by counterpart, not net Z force."""
    part = m.geom("workpiece").id
    forces = dict(pads_N=0., east_N=0., west_N=0., table_N=0.)
    wrench = np.zeros(6)
    for i, c in enumerate(d.contact):
        a, b = c.geom
        if part not in (a, b) or c.efc_address < 0:
            continue
        other = m.geom(b if a == part else a)
        name = other.name or m.mesh(other.dataid[0]).name
        group = "pads" if name in ("pad_l", "pad_r") else name
        mj.mj_contactForce(m, d, i, wrench)
        if wrench[0] > LOAD_EPS:
            forces[group+"_N"] += wrench[0]
    return forces


def replay(model, snapshot, target, at, dt, mu=.5, trace=None):
    """Continue an exact saved state. Keep controls and all evaluation times fixed."""
    m, d = copy.copy(model), copy.copy(snapshot)
    if m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST:
        raise ValueError("Trace alignment requires implicitfast")
    m.opt.timestep = dt / 1000
    n = round(5 / dt)
    if at % 5 or not math.isclose(n*dt, 5) or at > 350:
        raise ValueError("Misaligned control or scoring window")
    # Both sides of each part/fixture or part/table contact get the same coefficient.
    for geom in range(m.ngeom):
        if (m.geom(geom).name in ("workpiece", "table") or
                (m.geom_bodyid[geom] == m.body("slot").id and m.geom_contype[geom])):
            m.geom_friction[geom, 0] = mu
    checks = []
    for tick, cmd in trajectory(target):
        if tick <= RELEASE_TICK + at//5:
            continue
        d.ctrl[:] = cmd
        if trace is not None and tick <= 1020:
            for j in range(n):
                # implicitfast solves contacts at the beginning of each interval.
                # Pair the resulting forces with the saved pre-integration pose.
                t = (tick-RELEASE_TICK-1)*5+j*dt
                row = dict(ms=t, **pose(d))
                mj.mj_step(m, d)
                trace.append({k: round(float(v), 7) for k, v in (row | loads(m, d)).items()})
        else:
            mj.mj_step(m, d, nstep=n)
        if tick > 1020:
            checks.append(settled(d, d.mocap_pos[0, 0]))
    if len(checks) != 200 or any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise RuntimeError("Invalid branch")
    final = pose(d)
    # End loads refer to the final integration interval, pose to its end.
    return dict(outcome="ok" if all(checks) else "unseated",
                final_z_mm=round(float(final["z_mm"]), 3),
                final_angle_deg=round(final["angle_deg"], 3),
                **{f"end_{k}": round(v, 6) for k, v in loads(m, d).items()})


def events(rows):
    def first(field):
        return next(r["ms"] for r in rows if r[field] > LOAD_EPS)

    rail = [r for r in rows if r["east_N"] + r["west_N"] > LOAD_EPS]
    return dict(pads_off_ms=next(r["ms"] for r in rows if not r["pads_N"]),
                first_rail_ms=rail[0]["ms"], first_table_ms=first("table_N"),
                last_rail_before_350_ms=rail[-1]["ms"],
                edge_at_last_load_mm=rail[-1]["high_edge_mm"],
                below_8_ms=next((r["ms"] for r in rows if r["high_edge_mm"] < 8), None),
                peak_abs_angle_deg=round(max(abs(r["angle_deg"]) for r in rows), 3))


def simulate(m, mode, offset, z, capture):
    snapshots = {}

    def snapshot(model, d, tick, target):
        t = (tick-RELEASE_TICK)*5
        if t in (0, *FORKS):
            snapshots[t] = (copy.copy(d), target)

    options = dict(on_tick=snapshot if capture else None, release_z=z/1000)
    if mode == "fixed":
        result = trial(m, offset, mode, **options)
    else:
        with mj.Renderer(m, 480, 640) as sensor:
            result = trial(m, offset, mode, sensor, **options)
    return result, snapshots


def require_match(result, reference):
    for k in ("outcome", "final_z_mm", "release_error_mm"):
        if k in result and str(result[k]) != str(reference[k]):
            raise RuntimeError(f"Replay mismatch for {k}: {result} vs {reference}")


def run(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    full, summary, traces, branches = [], [], [], []
    for (flare, mode, offset), references in flipped_cases().items():
        case = dict(mode=mode, offset_mm=offset, flare_mm=flare)
        print(case, flush=True)
        for z in (28, 26, 30):
            steps = (*STEPS, .125, .0625) if z == 28 else STEPS
            for dt in steps:
                m = build(flare, dt)
                capture = z == 28 and dt in STEPS
                result, saved = simulate(m, mode, offset, z, capture)
                key = dict(**case, dt_ms=dt)
                full.append(dict(**key, release_z_cmd_mm=z) | result)
                if not capture:
                    continue
                require_match(result, references[dt])
                trace = []
                base = replay(m, *saved[0], 0, dt, trace=trace)
                require_match(base, result)
                traces.extend(key | row for row in trace)
                summary.append(key | dict(release_error_mm=result["release_error_mm"]) |
                               events(trace) | base)
                for at in FORKS:
                    # A no-change fork verifies the snapshot and the continuation.
                    require_match(replay(m, *saved[at], at, dt), result)
                    changes = [(other, .5) for other in STEPS if other != dt]
                    if at in (140, 200):
                        changes += [(dt, .3), (dt, .7)]
                    for new_dt, mu in changes:
                        branch = replay(m, *saved[at], at, new_dt, mu)
                        branches.append(key | dict(fork_ms=at, new_dt_ms=new_dt,
                                                   mu=mu, original=result["outcome"]) | branch)
    for name, rows in (("runs", full), ("events", summary), ("traces", traces),
                       ("branches", branches)):
        save(out / (name+".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    run()
