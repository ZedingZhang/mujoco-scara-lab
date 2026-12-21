"""SCARA grasp and cross-table transfer in MuJoCo with a moving collision obstacle."""

import copy
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np

import reflex as r
from continuous_data import cell, p

arm, mj = p.arm, p.mj
SCENES = ("clear", "center", "offset", "cross", "miss", "combined", "wall", "persistent")
LANE = 42.0
K = 32


def model():
    xml = ET.fromstring(arm.cell_xml(6, 4))
    cell.configure(xml)
    world = xml.find("worldbody")
    ET.SubElement(
        world, "camera", name="corridor", pos=".240 -.040 .054", xyaxes="0 1 0 0 0 1", fovy="48"
    )
    ET.SubElement(xml.find("asset"), "material", name="barrier", rgba="1 0 1 1", emission=".65")
    for name, half in [("post", 0.012), ("wall", 0.076)]:
        body = ET.SubElement(world, "body", name=name, mocap="true", pos="0 0 -.3")
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            size=f".007 {half} .048",
            material="barrier",
            contype="2",
            conaffinity="1",
        )
    # Finger shells also collide with the barrier, without changing their part contacts.
    for name in ("left", "right"):
        world.find(f".//body[@name='{name}']/geom").set("conaffinity", "2")
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.opt.timestep = 0.00025
    m.geom("workpiece").friction[0] = 0.2
    return m


def settings(seed):
    rng = np.random.default_rng([1804, seed])
    sign = (-1) ** seed
    return {
        "sign": sign,
        "onset": int(rng.integers(6, 9)),
        "speed": rng.uniform(7, 10),
        "offset": rng.uniform(10, 18),
        "miss": sign * rng.uniform(27, 36),
    }


def obstacle(scene, cfg, k):
    if k < cfg["onset"] or scene in ("clear", "miss", "persistent"):
        return None
    if scene in ("cross", "combined"):
        return cfg["sign"] * np.clip((k - cfg.get("crossing", 14)) * cfg["speed"], -70, 70)
    if scene == "offset":
        return cfg["sign"] * cfg["offset"]
    return 0.0


def sample(m, d, renderer):
    view = copy.copy(d)
    mj.mj_forward(m, view)
    renderer.update_scene(view, camera="corridor")
    return renderer.render()


def lift(m, d, offset, first):
    # An erroneous grasp center makes both fingers close next to the part.
    if first:
        d.qpos[:6] = d.ctrl[:] = arm.ik(arm.PICK, 0.083, arm.OPEN, y=arm.Y + offset / 1000)
        mj.mj_forward(m, d)
    else:
        # Reopen and return to the pickup center on the very same physics state.
        start = r.encoders(m, d.qpos[:6])[1]
        for k in range(1, 121):
            y = start + (offset - start) * p.smooth((k - 30) / 80)
            d.ctrl[:] = arm.ik(arm.PICK, 0.083, arm.OPEN, y=arm.Y + y / 1000)
            mj.mj_step(m, d, nstep=20)
    for tick, q in arm.trajectory(arm.DROP):
        d.ctrl[:] = arm.ik(arm.PICK, q[2], q[4], y=arm.Y + offset / 1000)
        mj.mj_step(m, d, nstep=20)
        if tick == 480:
            break


class Transfer:
    def __init__(self, m, renderer, net, scene, seed, skill, mode="full", spec=None):
        self.m, self.renderer = m, renderer
        self.cfg = settings(seed)
        self.scene, self.skill, self.mode = scene, skill, mode
        self.policy = r.Reflex(net, mode)
        self.d = mj.MjData(m)
        if spec is not None:
            r.data.setup(m, self.d, spec)
        self.ids = {m.geom(name).id for name in ("post", "wall")}
        self.log = []
        self.contact = False
        self.retries = 0
        self.attempt = 0
        self.k = 0
        self.y = 0.0
        self.cleared = False
        self.missed = False

    def observe(self, skill):
        start = perf_counter()
        rgb = sample(self.m, self.d, self.renderer)
        enc = r.encoders(self.m, self.d.qpos[:6])
        choice, vision = self.policy.infer(rgb, enc, skill, self.attempt)
        elapsed = (perf_counter() - start) * 1000
        self.log.append(
            {
                "k": self.k if skill else -1,
                "skill": skill,
                "attempt": self.attempt,
                "x_mm": enc[0],
                "y_mm": enc[1],
                "jaw_mm": enc[3] + 16.5,
                "seen_y": vision[0],
                "span": vision[1],
                "choice": choice,
                "ms": elapsed,
            }
        )
        return choice

    def grasp(self, resume=False):
        for attempt in range(2):
            self.attempt = attempt
            off = self.scene == "persistent" or (not attempt and self.scene in ("miss", "combined"))
            lift(self.m, self.d, self.cfg["miss"] if off else 0.0, not attempt and not resume)
            choice = self.observe(0)
            if attempt == 0:
                self.missed = self.d.qpos[8] < 0.06
            if choice == "retry" and not attempt:
                self.retries += 1
                continue
            return "carry" if choice == "straight" else choice
        return "invalid"

    def place_obstacle(self, k):
        y = None if self.cleared else obstacle(self.scene, self.cfg, k)
        if y is None:
            self.d.mocap_pos[4:] = [0, 0, -0.3]
        else:
            self.d.mocap_pos[5 if self.scene == "wall" else 4] = [0, arm.Y + y * 0.001, 0.048]

    def carry(self, *, brake=False, record=None):
        # Keep the simulated obstacle clock advancing even during a longitudinal pause.
        pauses = 0
        while self.k < K:
            k = self.k
            self.place_obstacle(k + pauses)
            action = self.observe(self.skill)
            if action not in ("north", "south", "hold", "straight"):
                return action
            obs = self.log[-1]
            pause = brake and -46 <= obs["x_mm"] < -33 and obs["span"] > 0 and abs(obs["y_mm"]) < 28
            if pause and pauses >= 8:
                return "brake_timeout"
            target = {"north": LANE, "south": -LANE, "hold": self.y, "straight": 0.0}[action]
            delta = np.clip(target - self.y, -8.0, 8.0)
            for tick in range(1, 21):
                t = k if pause else k + tick / 20
                self.place_obstacle(k + pauses + tick / 20)
                x = arm.PICK + (arm.DROP - arm.PICK) * p.smooth(t / K)
                y = arm.Y + (self.y + delta * tick / 20) * 0.001
                self.d.ctrl[:] = arm.ik(x, 0.083, arm.CLOSED, y=y)
                mj.mj_step(self.m, self.d, nstep=20)
                if record:
                    record(self.d)
                if any(i in self.ids for pair in self.d.contact.geom for i in pair):
                    self.contact = True
                    return "contact"
            self.y += delta
            if pause:
                pauses += 1
            else:
                self.k += 1
        mj.mj_step(self.m, self.d, nstep=720)
        return "arrived"

    def score(self, status):
        d = self.d
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError("Unstable simulation")
        error = np.linalg.norm(d.qpos[6:8] - [arm.DROP, arm.Y]) * 1000
        held = d.qpos[8] > 0.06
        side = next(
            (np.sign(t["y_mm"]) for t in self.log if t["k"] == 16 and abs(t["y_mm"]) > 5), 0
        )
        return {
            "status": status,
            "missed": int(self.missed),
            "retries": self.retries,
            "contact": int(self.contact),
            "held": int(held),
            "error_mm": error,
            "side": int(side),
            "delivered": int(status == "arrived" and held and error <= 2 and not self.contact),
        }
