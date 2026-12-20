"""SO-101 simulation adapter. No serial device access. SI units, radians."""

from hashlib import sha256
from math import acos, asin, atan2, cos, hypot, pi, sin, sqrt
from xml.etree import ElementTree as ET

import numpy as np

from vision import ROOT, mj, smooth

from arm import Y, cell_xml  # isort: skip

REVISION = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
ASSETS = ROOT / ".venv/so101"
OUT = ROOT / "week8"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BASE_X, BASE_Y = 0.065, 0.204
PICK = 0.015
OFFSET = 0.0075
TIP = 0.113
JAW = 0.205
OPEN, CLOSED = 0.35, JAW - 0.00055
DT = 0.020
TICK = 2 * pi / 4096


def assets(download=False):
    from urllib.request import urlopen

    url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/robotstudio_so101"
    for line in (OUT / "sha256.txt").read_text().splitlines():
        digest, path = line.split()
        file = ASSETS / path
        if file.exists() and sha256(file.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise ValueError(f"Missing or changed {path}. Run .venv/bin/python so101.py")
        print("Fetching", path, flush=True)
        with urlopen(f"{url}/{path}", timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path}")
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(data)


def model(width_mm=30.0, *, configure_cell=None):
    assets()
    xml = ET.fromstring(cell_xml(6, 4))
    arm = ET.parse(ASSETS / "so101.xml")
    xml.set("model", "SO-101 loading cell")
    xml.find("compiler").set("meshdir", str(ASSETS / "assets"))
    xml.find("option").set("timestep", ".00025")
    xml.find("asset").extend(arm.find("asset"))
    xml.find("default").extend(arm.find("default"))
    xml.remove(xml.find("actuator"))
    xml.append(arm.find("actuator"))
    world = xml.find("worldbody")
    world.find(".//geom[@name='workpiece']").set("size", f"{width_mm / 2000} .010 .006")
    base = arm.find("worldbody/body")
    base.set("pos", f"{BASE_X} {BASE_Y} .045")
    base.set("quat", "1 0 0 -1")
    ET.SubElement(
        world,
        "geom",
        type="box",
        size=".05 .055 .0225",
        pos=f"{BASE_X} {BASE_Y - 0.02} .0225",
        material="slate",
    )
    world.remove(world.find("body[@name='base']"))
    world.insert(list(world).index(world.find("body[@name='part']")), base)
    for obj in world:
        if obj.get("pos", "").startswith("-.115 "):
            obj.set("pos", obj.get("pos").replace("-.115 ", f"{PICK} "))
    # Two fingertip extensions, faces parallel at nominal grip. Transform
    # the right pad into the moving hinge frame at the design angle.
    fixed = base.find(".//body[@name='gripper']")
    moving = base.find(".//body[@name='moving_jaw_so101_v1']")
    x, z = OFFSET + 0.018 - 0.0202, -TIP + 0.0234
    ET.SubElement(fixed, "geom", name="pad_l", pos=f"{OFFSET - 0.018} 0 {-TIP}", **{"class": "pad"})
    ET.SubElement(
        moving,
        "geom",
        name="pad_r",
        size=".003 .005 .008",
        **{"class": "pad"},
        pos=f"{cos(JAW) * x + sin(JAW) * z} {-sin(JAW) * x + cos(JAW) * z} .0188",
        quat=f"{cos(JAW / 2)} 0 0 {-sin(JAW / 2)}",
    )
    for body, segment in [
        (fixed, "-.009 0 -.101 -.0105 0 -.112"),
        (moving, "-.012 -.078 .0188 -.013 -.089 .0188"),
    ]:
        ET.SubElement(
            body, "geom", type="capsule", size=".002", fromto=segment, material="metal", mass="0"
        )
    ET.SubElement(fixed, "site", name="tcp", pos=f"{OFFSET} 0 {-TIP}", group="3")
    if configure_cell is not None:
        configure_cell(xml)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.geom("workpiece").friction[0] = 0.2
    if tuple(m.joint(i).name for i in range(6)) != JOINTS or m.nq != 13:
        raise ValueError("Unexpected model layout")
    return m


def ik(x, z, jaw, *, y=Y, yaw=0.):
    """Vertical tool with planar yaw. Link offsets from pinned MJCF."""
    dx = x - OFFSET * cos(yaw) - BASE_X
    dy = BASE_Y - 0.0388353 - y + OFFSET * sin(yaw)
    radius = hypot(dx, dy)
    pan = -atan2(dx, dy) - asin(0.0001778 / radius)
    reach = sqrt(radius**2 - 0.0001778**2) - 0.0303992
    height = z + TIP + 0.0611 - 0.1166 - 0.045
    a, b = hypot(0.028, 0.11257), hypot(0.1349, 0.0052)
    phi = atan2(0.11257, 0.028)
    angle = acos((reach**2 + height**2 - a * a - b * b) / (2 * a * b))
    lift = phi - atan2(height, reach) - atan2(b * sin(angle), a + b * cos(angle))
    elbow = angle - phi + atan2(0.0052, 0.1349)
    return np.array(
        [pan, lift, elbow, pi / 2 - lift - elbow, pi / 2 + pan + 2 * atan2(0.0172091, 0.706897) + yaw, jaw]
    )


def checked(m, q, previous=None):
    q = TICK * np.rint(np.asarray(q) / TICK)
    lo, hi = m.jnt_range[:6].T
    if q.shape != (6,) or not np.isfinite(q).all() or np.any((q < lo) | (q > hi)):
        raise ValueError("Invalid joint command")
    if previous is not None and np.max(abs(q - previous)) > 2.0 * DT:
        raise ValueError("Command exceeds simulated slew limit")
    return q


class Motion:
    def __init__(self, m, record=None):
        self.m, self.d, self.record = m, mj.MjData(m), record
        self.pose = np.array([PICK - 0.003, 0.083, OPEN])
        self.d.qpos[:6] = self.d.ctrl[:] = checked(m, ik(*self.pose))
        mj.mj_forward(m, self.d)

    def fork(self):
        import copy

        other = copy.copy(self)
        other.d = copy.copy(self.d)
        return other

    def move(self, ticks, x=None, z=None, jaw=None, wait=0, slot=None, sample=None):
        start = self.pose
        x0 = self.d.mocap_pos[0, 0]
        self.pose = np.array([b if b is not None else a for a, b in zip(start, (x, z, jaw))])
        for i in range(1, ticks + wait + 1):
            cmd = ik(*(start + (self.pose - start) * smooth(i / ticks)))
            self.d.ctrl[:] = checked(self.m, cmd, self.d.ctrl)
            if slot is not None:
                self.d.mocap_pos[0, 0] = x0 + (slot - x0) * smooth((i - 2.5) / 15)
            for _ in range(4):
                mj.mj_step(self.m, self.d, nstep=round(DT / 4 / self.m.opt.timestep))
                if sample:
                    sample(self.d)
            if self.record:
                self.record(self.d)


if __name__ == "__main__":
    assets(download=True)
    print("SO-101 checked", model().nu, "actuators")
