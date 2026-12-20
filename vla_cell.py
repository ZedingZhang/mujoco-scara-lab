"""Language-guided four-socket pick and place, with real MuJoCo contacts."""

import copy
import itertools
from xml.etree import ElementTree as ET

import numpy as np

import planar as p
from study import save

OUT = p.ROOT / "week13"
COLORS = ("red", "green", "blue", "yellow")
RGB = np.array([[0.88, 0.04, 0.04], [0.04, 0.74, 0.16], [0.045, 0.22, 0.98], [0.94, 0.78, 0.025]])
# Fixed, calibrated Cartesian actions in camera row-major order, in mm.
ACTIONS = np.array([[-29, 67, 0], [44, 67, 0], [-29, -17, 0], [44, -17, 0]], float)
TEMPLATES = (
    "Place the part in the {} socket.",
    "Use the {} fixture.",
    "The destination for this piece is the {} holder.",
    "Move it to the {} slot.",
)
LETTERS = "ABCD"


def configure(xml):
    p.configure(xml)
    world = xml.find("worldbody")
    slot = world.find("body[@name='slot']")
    for parent in (slot, world.find("body[@name='part']")):
        for geom in list(parent.findall("geom")):
            if geom.get("name") in ("lime", "pink", "red", "navy"):
                parent.remove(geom)
    for i in range(4):
        body = slot if i == 0 else copy.deepcopy(slot)
        if i:
            body.set("name", f"slot{i}")
            world.append(body)
        body.set("pos", f"{p.DROP + ACTIONS[i, 0] / 1000} {p.arm.Y + ACTIONS[i, 1] / 1000} 0")
        for k, geom in enumerate(body.findall("geom")):
            geom.set("name", f"socket{i}_{k}")
            geom.attrib.pop("material", None)
            geom.set("rgba", "1 0 0 1")
    ET.SubElement(world, "camera", name="board", pos=".1225 -.015 .365", fovy="32")


def model(robot):
    if robot == "so101":
        return p.so.model(configure_cell=configure)
    xml = ET.fromstring(p.arm.cell_xml(6, 4))
    configure(xml)
    m = p.mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.opt.timestep = 0.00025
    m.geom("workpiece").friction[0] = 0.2
    return m


def scenes():
    # Group permutations by cyclic relabelling. Each color occurs equally at each position.
    groups = list(itertools.permutations([1, 2, 3]))
    for split, ids, reps in [
        ("train", range(4), 6),
        ("val", [4], 2),
        ("layout", [5], 6),
        ("stress", [5], 6),
    ]:
        for group in ids:
            for shift in range(4):
                for rep in range(reps):
                    yield (
                        split,
                        group,
                        shift,
                        rep,
                        tuple((x + shift) % 4 for x in (0, *groups[group])),
                    )


def setup(m, d, spec):
    split, g, s, r, layout = spec
    rng = np.random.default_rng([131, g, s, r, 1 if split == "stress" else 0])
    delta = rng.uniform(-1, 1, 2) * (3.5 if split == "stress" else 1.0)
    d.mocap_pos[:, :2] = [p.DROP, p.arm.Y] + (ACTIONS[:, :2] + delta) * 0.001
    for i, color in enumerate(layout):
        rgb = RGB[color] * rng.uniform(0.78, 1.05, 3)
        for k in range(4):
            m.geom(f"socket{i}_{k}").rgba[:3] = rgb
    p.mj.mj_forward(m, d)
    return delta


def image(m, d, v, spec):
    v.update_scene(d, camera="board")
    rgb = v.render()
    split, g, s, r, _ = spec
    rng = np.random.default_rng([132, g, s, r])
    if split == "stress":
        rgb = p.sensor(
            rgb,
            (*rng.integers(-15, 16, 2), rng.uniform(-6, 6), 10.0),
            90000 + g * 100 + s * 10 + r,
            0,
        )
    return np.clip(rgb * rng.uniform(0.83, 1.12) + rng.normal(0, 1.5, rgb.shape), 0, 255).astype(
        np.uint8
    )


def parked(m, robot):
    if robot == "so101":
        return p.so.Motion(m).d
    d = p.mj.MjData(m)
    d.qpos[:6] = d.ctrl[:] = p.arm.ik(p.arm.PICK, 0.083, p.arm.OPEN)
    p.mj.mj_forward(m, d)
    return d


def render_set():
    OUT.mkdir(exist_ok=True)
    images, labels = [], []
    for robot in p.ROBOTS:
        m = model(robot)
        d = parked(m, robot)
        with p.mj.Renderer(m, 320, 320) as v:
            for i, spec in enumerate(scenes()):
                split, g, s, r, layout = spec
                if robot == "so101" and split in ("train", "val"):
                    continue
                dx, dy = setup(m, d, spec)
                pixels = image(m, d, v, spec)
                frame = len(images)
                images.append(pixels)
                for color in range(4):
                    for template in (0, 1) if split in ("train", "val") else (0, 2, 3):
                        labels.append(
                            {
                                "frame": frame,
                                "robot": robot,
                                "scene": i,
                                "split": split,
                                "group": g,
                                "shift": s,
                                "rep": r,
                                "layout": " ".join(COLORS[x] for x in layout),
                                "dx": dx,
                                "dy": dy,
                                "template": template,
                                "instruction": TEMPLATES[template].format(COLORS[color]),
                                "target": layout.index(color),
                            }
                        )
    save(OUT / "labels.csv", p.vision.clean(labels))
    np.savez_compressed(OUT / "images.npz", rgb=np.stack(images))
    print(len(images), "frames", len(labels), "instruction-action pairs")


def execute(m, robot, shot, spec, action, record=None):
    if action not in range(4):
        raise ValueError("Unknown action")
    a = p.Branch(m, robot, shot, p.ZERO, record)
    setup(m, a.d, spec)
    target = a.d.mocap_pos[action, :2].copy()
    a.move(264, pose=ACTIONS[action], wait=36)
    a.move(168, z=p.RELEASE, wait=32)
    error = np.linalg.norm(a.d.qpos[6:8] - target) * 1000
    held = (
        a.d.qpos[8] > 0.022
        and np.linalg.norm(a.d.qpos[6:8] - [p.DROP, p.arm.Y] - a.pose[:2] * 0.001) < 0.004
    )
    a.move(60, jaw=p.so.OPEN if robot == "so101" else p.arm.OPEN, wait=40)
    a.move(168, z=p.HEIGHT, wait=28)
    checks = []

    def check(d):
        # Preserve the actual board state. Only the scoring copy changes its reference origin.
        view = copy.copy(d)
        view.mocap_pos[0, :2] = target
        checks.append(p.seated(view, np.eye(2)))

    a.move(200, check=check)
    if any(w.number for w in a.d.warning) or not np.isfinite(a.d.qpos).all():
        raise RuntimeError("Unstable simulation")
    return {
        "action": action,
        "error_mm": error,
        "held": int(held),
        "seated": int(held and len(checks) == 200 and all(checks)),
        "sim_s": a.d.time,
    }


if __name__ == "__main__":
    render_set()
