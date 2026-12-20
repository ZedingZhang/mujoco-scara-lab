"""Bounded residual adjustments between vision approval and the original opening ramp."""
import copy

import numpy as np

from vision import ROOT, DROP, PICK, CLOSED, OPEN, ik, mj, model, settled, smooth, trajectory

OUT = ROOT / "week6"
ACTIONS = np.array([-6., -4., -2., -1., 0., 1., 2., 4., 6.])
HORIZON = 3
INPUTS = 6


def training_start(m):
    """Warm start from a physics grasp, never weld or reposition the held part."""
    d = mj.MjData(m)
    d.qpos[:6] = d.ctrl[:] = ik(PICK, .083, OPEN)
    mj.mj_forward(m, d)
    for tick, cmd in trajectory(DROP):
        d.ctrl[:] = cmd
        mj.mj_step(m, d, nstep=round(.005/m.opt.timestep))
        if tick == 950:
            break
    if d.qpos[8] < .022:
        raise RuntimeError("Missed grasp")
    return d


def mlp(weights, obs):
    x = np.asarray(obs, dtype=np.float32)
    for i in ("0", "2", "4"):
        x = weights[i+".weight"] @ x + weights[i+".bias"]
        if i != "4":
            x = np.tanh(x)
    return x


def infer(weights, obs):
    # Reflect sensors and action order together to enforce left/right symmetry.
    mirror = obs.copy()
    mirror[[0, 3, 4]] *= -1
    return (mlp(weights, obs)+mlp(weights, mirror)[::-1])*.5


def load_actor(directory=OUT):
    with np.load(directory/"actor.npz", allow_pickle=False) as data:
        return dict(data)


def observe(left, right, z_mm, previous_diff, previous_dx, stage):
    # Only proprioception and simulated per-finger external vertical loads.
    return np.array([(left-right)/3, (left+right)/4, (z_mm-22.5)*2,
                     previous_diff/3, previous_dx/6, stage/2], dtype=np.float32)


def action(policy, obs, weights=None, rng=None):
    if policy == "probe":
        return 4
    if policy == "fixed":
        return 4+2*int(np.sign(obs[0]))
    if policy == "adaptive":
        # Halve the initial 4 mm increment after each observed sign reversal.
        step = 4 if obs[4] == 0 else round(abs(obs[4])*6)
        if obs[3]*obs[0] < 0:
            step = max(1, step//2)
        return int(np.argmin(abs(ACTIONS-step*np.sign(obs[0]))))
    if policy != "ppo":
        raise ValueError(policy)
    logits = infer(weights, obs)
    if rng is None:
        return int(logits.argmax())
    probs = np.exp(logits-logits.max())
    return int(rng.choice(len(probs), p=probs/probs.sum()))


class Contact:
    def __init__(self, m, snapshot, target, record=None):
        self.m, self.d = m, copy.copy(snapshot)
        self.base = self.target = target
        self.substeps = round(.005/m.opt.timestep)
        self.ids = [m.body(name).id for name in ("left", "right")]
        self.record = record
        self.peak = 0.
        self.calls = 0

    def error(self):
        # Privileged labels for training reward and reporting only.
        return float((self.d.qpos[6]-self.d.mocap_pos[0, 0])*1000)

    def step(self, cmd):
        self.d.ctrl[:] = cmd
        mj.mj_step(self.m, self.d, nstep=self.substeps)
        self.calls += 1
        if self.record:
            self.record(self.d)

    def probe(self):
        for j in range(1, 31):
            z = .028-.0055*smooth(j/24)
            self.step(ik(DROP+self.target/1000, z, CLOSED))
            mj.mj_rnePostConstraint(self.m, self.d)
            left, right = self.d.cfrc_ext[self.ids, 5]
            self.peak = max(self.peak, abs(left), abs(right))
        return float(left), float(right), float(self.d.qpos[2]*1000)

    def lift_move(self, delta):
        for j in range(1, 33):
            z = .0225+.0055*smooth(j/22)
            self.step(ik(DROP+self.target/1000, z, CLOSED))
        start = self.target
        self.target = min(22., max(-22., start+delta))
        if self.target != start:
            if self.d.qpos[2] < .027:
                raise RuntimeError("Insufficient lift clearance")
            for j in range(1, 53):
                x = start+(self.target-start)*smooth(j/36)
                self.step(ik(DROP+x/1000, .028, CLOSED))
        return self.target-start

    def release(self):
        d = self.d
        carried = d.qpos[8] > .022 and abs(d.qpos[6]-(DROP+self.target/1000)) < .004
        checks = []
        for tick, cmd in trajectory(DROP+self.target/1000):
            if tick > 950:
                self.step(cmd)
                if tick > 1020:
                    checks.append(settled(d, d.mocap_pos[0, 0]))
        if any(w.number for w in d.warning) or len(checks) != 200 or not np.isfinite(d.qpos).all():
            raise RuntimeError("Unstable release")
        return "slip" if not carried else "ok" if all(checks) else "unseated"

    def run(self, policy, weights=None, rng=None, noise=None):
        initial = before = self.error()
        previous_diff = previous_dx = 0.
        steps, transitions = [], []
        for i in range(0 if policy == "hybrid" else HORIZON):
            left, right, z = self.probe()
            if noise is not None:
                left, right = left+noise[i, 0], right+noise[i, 1]
            obs = observe(left, right, z, previous_diff, previous_dx, i)
            active = max(left, right) >= .5
            idx = action(policy, obs, weights, rng) if active else 4
            dx = self.lift_move(ACTIONS[idx])
            after = self.error()
            # A 0 action terminates. Alignment reward measures actual motion including slip.
            if active:
                reward = .5*(abs(before)-abs(after)) - .1 - .02*abs(dx)
                transitions.append([obs, idx, reward])
            steps.append(dict(stage=i+1, left_N=left, right_N=right, z_mm=z,
                              active=int(active), request_mm=ACTIONS[idx], dx_mm=dx,
                              before_mm=before, after_mm=after))
            if not dx:
                break
            previous_diff, previous_dx, before = left-right, dx, after
        release = self.error()
        outcome = self.release()
        if transitions:
            transitions[-1][2] += (2. if abs(release) <= 1 else 0.) + (1. if outcome=="ok" else -1.)
        return dict(method=policy, outcome=outcome, initial_error_mm=initial, release_error_mm=release,
                    final_cmd_mm=self.target, final_z_mm=float(self.d.qpos[8]*1000),
                    probes=len(steps), moves=sum(bool(s["dx_mm"]) for s in steps),
                    peak_N=float(self.peak), sim_s=float(self.d.time)), steps, transitions
