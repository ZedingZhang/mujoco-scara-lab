"""Week 9. Relative RGB pose and physical placement in a moving rectangular socket.
Pose vectors contain global offsets from nominal drop in mm, mm, degrees.
"""

import copy
from math import atan2, cos, degrees, radians, sin, tan
from xml.etree import ElementTree as ET

import numpy as np

import vision  # isort: skip
import arm
import so101 as so
from vision import DROP, ROOT, mj, smooth

OUT = ROOT / "week9"
ROBOTS = ("scara", "so101")
METHODS = ("fixed", "x", "xy", "pose", "servo")
DOMAINS = ("nominal", "large", "drift", "combined")
N = 32
ZERO = np.zeros(3)
LIMIT = np.array([10.0, 10.0, 12.0])
RANGE = np.array([22.0, 20.0, 30.0])
HEIGHT = 83.0
RELEASE = 28.0


def configure(xml):
    world = xml.find("worldbody")
    slot = world.find("body[@name='slot']")
    part = world.find("body[@name='part']")
    slot.remove(slot.find("geom[@name='fiducial']"))
    # Two additional flared end stops. The throat is 32 x 22 mm.
    for side, name in ((-1, "front"), (1, "back")):
        profile = [(11, 0), (28, 0), (28, 18), (16, 18), (11, 4)]
        vertices = " ".join(f"{x} {side * y} {z}" for y, z in profile for x in (-22, 22))
        ET.SubElement(xml.find("asset"), "mesh", name=name, scale=".001 .001 .001", vertex=vertices)
        ET.SubElement(slot, "geom", type="mesh", mesh=name, material="blue")
    ET.SubElement(
        world, "camera", name="pose", pos=".115 -.280 .245", xyaxes="1 0 0 0 .210 .240", fovy="29"
    )
    # Colored stickers have zero mass and zero collision masks.
    for name, body, color, x, y, z, r in [
        ("lime", slot, "0 1 0", -24, -34, 18, 3),
        ("pink", slot, "1 0 1", 24, -34, 18, 3),
        ("red", part, "1 0 0", -10, -6, 6, 1.8),
        ("navy", part, "0 0 1", 10, -6, 6, 1.8),
    ]:
        ET.SubElement(
            xml.find("asset"), "material", name=name, rgba=color + " 1", emission=".85", specular="0"
        )
        ET.SubElement(
            body,
            "geom",
            type="cylinder",
            pos=f"{x * 0.001} {y * 0.001} {(z + 0.1) * 0.001}",
            size=f"{r * 0.001} .0001",
            name=name,
            material=name,
            mass="0",
            contype="0",
            conaffinity="0",
        )


def model(robot):
    if robot == "so101":
        return so.model(configure_cell=configure)
    if robot != "scara":
        raise ValueError(robot)
    xml = ET.fromstring(arm.cell_xml(6, 4))
    configure(xml)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.opt.timestep = 0.00025
    m.geom("workpiece").friction[0] = 0.2
    return m


def pickup(m, robot):
    if robot == "so101":
        from transfer import grasp

        sim = grasp(m)
        sim.move(42, x=DROP, wait=10)
        d = sim.d
    else:
        d = mj.MjData(m)
        d.qpos[:6] = d.ctrl[:] = arm.ik(arm.PICK, 0.083, arm.OPEN)
        mj.mj_forward(m, d)
        for tick, cmd in arm.trajectory(DROP):
            d.ctrl[:] = cmd
            mj.mj_step(m, d, nstep=20)
            if tick == 800:
                break
    if d.qpos[8] < 0.08 or abs(d.qpos[6] - DROP) > 0.004:
        raise RuntimeError("Missed shared grasp")
    return d


def angle(x):
    return (x + 180) % 360 - 180


def rotation(yaw):
    c, s = cos(radians(yaw)), sin(radians(yaw))
    return np.array([[c, -s], [s, c]])


def place_slot(d, pose):
    x, y, yaw = pose
    d.mocap_pos[0, :2] = DROP + x * 0.001, arm.Y + y * 0.001
    d.mocap_quat[0] = cos(radians(yaw) / 2), 0, 0, sin(radians(yaw) / 2)


def joint_target(m, robot, pose, z, jaw):
    x, y, yaw = pose
    solver = arm.ik if robot == "scara" else so.ik
    q = np.asarray(solver(DROP + x * 0.001, z * 0.001, jaw, y=arm.Y + y * 0.001, yaw=radians(yaw)))
    if not np.isfinite(q).all() or np.any(q < m.jnt_range[:6, 0]) or np.any(q > m.jnt_range[:6, 1]):
        raise ValueError(f"Unreachable {robot} command {q}")
    return q


def capture(m, d, renderer):
    # Refresh transforms on a copy so observing never perturbs a branch.
    view = copy.copy(d)
    mj.mj_forward(m, view)
    renderer.update_scene(view, camera="pose")
    return renderer.render()


def unproject(u, v, z):
    # Inverse pinhole intersection with a constant-height plane (mm).
    focal = 240 / tan(radians(29 / 2))
    c, s = np.array([240.0, 210.0]) / np.hypot(240, 210)
    a, b = (u - 319.5) / focal, (239.5 - v) / focal
    depth = (245 - z) / (s - b * c)
    return np.array([a * depth, -240 + (c + b * s) * depth])


def estimate(rgb, z):
    """Return planar residual from RGB and commanded height only."""
    r, g, b = rgb.transpose(2, 0, 1)
    masks = [
        (g > 140) & (r < 80) & (b < 80),
        (g < 80) & (r > 140) & (b > 140),
        (r > 195) & (g < 35) & (b < 55),
        (b > 145) & (r < 60) & (g < 60),
    ]
    points = []
    for mask, height in zip(masks, (18.2, 18.2, z + 5.7, z + 5.7)):
        rows, cols = np.nonzero(mask)
        if not 18 <= len(rows) <= 500:
            return None
        core = (abs(rows - np.median(rows)) < 12) & (abs(cols - np.median(cols)) < 12)
        rows, cols = rows[core], cols[core]
        if len(rows) < 18:
            return None
        points.append(unproject(cols.mean(), rows.mean(), height))
    poses = []
    for (left, right), width, offset in [(points[:2], 48, 34), (points[2:], 20, 6)]:
        dx, dy = right - left
        if abs(np.hypot(dx, dy) - width) > 2:
            return None
        yaw = degrees(atan2(dy, dx))
        center = (left + right) / 2 + rotation(yaw)[:, 1] * offset
        poses.append(np.r_[center, yaw])
    delta = poses[0] - poses[1]
    delta[2] = angle(delta[2])
    return delta


def cases(index):
    # Same signs and relative magnitudes across domains, platforms and policies.
    rng = np.random.default_rng([901, index])
    pose = rng.uniform(-1, 1, 3) * [8, 7, 12]
    drift = rng.uniform(-1, 1, 3) * [7, 6, 10]
    optics = (*map(int, rng.integers(-12, 13, 2)), rng.uniform(-3, 3), 8.0)
    clean = (0, 0, 0.0, 0.0)
    yield "nominal", pose, ZERO, clean
    yield "large", pose * 2, ZERO, clean
    yield "drift", pose, drift, clean
    yield "combined", pose * 2, drift, optics


def sensor(rgb, optics, index, stage):
    from PIL import Image, ImageFilter

    dx, dy, roll, noise = optics
    if not noise:
        return rgb
    img = Image.fromarray(rgb).rotate(roll, Image.Resampling.BILINEAR, translate=(dx, dy))
    img = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), dtype=np.float32)
    rng = np.random.default_rng([902, index, stage])
    return np.clip(img + noise * rng.standard_normal(img.shape, dtype=np.float32), 0, 255).astype(
        np.uint8
    )


def command(method, start, delta):
    if method == "fixed":
        return ZERO
    if delta is None:
        return None
    axes = {"x": 1, "xy": 2, "pose": 3, "servo": 3, "retry": 3}[method]
    step = np.clip(delta, -LIMIT, LIMIT)
    step[axes:] = 0
    return np.clip(start + step, -RANGE, RANGE)


def truth(d):
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, d.qpos[9:13])
    return rot.reshape(3, 3)


def errors(d, goal):
    p = (d.qpos[6:8] - d.mocap_pos[0, :2]) * 1000
    r = truth(d)
    return (*p, np.hypot(*p), abs(angle(degrees(atan2(r[1, 0], r[0, 0])) - goal[2])))


def seated(d, frame):
    # All eight corners must fit the rotated throat, with 0.1 mm tolerance.
    r = truth(d)
    span = np.abs(frame @ r[:2]) @ np.array([0.015, 0.010, 0.006])
    offset = np.abs(frame @ (d.qpos[6:8] - d.mocap_pos[0, :2]))
    return (
        offset[0] + span[0] <= 0.0161
        and offset[1] + span[1] <= 0.0111
        and abs(d.qpos[8] - 0.006) < 0.0003
        and r[2, 2] >= 0.99939
        and np.linalg.norm(d.qvel[6:9]) < 0.005
        and np.linalg.norm(d.qvel[9:]) < 0.1
    )


class Branch:
    def __init__(self, m, robot, snapshot, initial, record=None):
        self.m, self.robot, self.d = m, robot, copy.copy(snapshot)
        self.pose, self.z, self.slot = ZERO, HEIGHT, initial
        self.record = record
        self.jaw = arm.CLOSED if robot == "scara" else so.CLOSED
        self.period = 1 if robot == "scara" else 4
        place_slot(self.d, initial)

    def move(self, ticks, *, pose=None, z=None, jaw=None, slot=None, wait=0, check=None):
        pose = self.pose if pose is None else pose
        z = self.z if z is None else z
        jaw = self.jaw if jaw is None else jaw
        d = self.d
        for tick in range(1, ticks + wait + 1):
            if slot is not None:
                place_slot(d, self.slot + (slot - self.slot) * smooth((tick - 10) / 60))
            if (tick - 1) % self.period == 0:
                t = smooth((tick - 1 + self.period) / ticks)
                q = joint_target(
                    self.m,
                    self.robot,
                    self.pose + (pose - self.pose) * t,
                    self.z + (z - self.z) * t,
                    self.jaw + (jaw - self.jaw) * t,
                )
                if self.robot == "so101":
                    q = so.checked(self.m, q, d.ctrl)
                d.ctrl[:] = q
            mj.mj_step(self.m, d, nstep=20)
            if check:
                check(d)
            if self.record:
                self.record(d)
        self.pose, self.z, self.jaw = pose, z, jaw
        if slot is not None:
            self.slot = slot

    def release(self, goal):
        d = self.d
        carried = (
            d.qpos[8] > 0.022
            and np.linalg.norm(d.qpos[6:8] - [DROP, arm.Y] - self.pose[:2] * 0.001) < 0.004
        )
        self.move(60, jaw=so.OPEN if self.robot == "so101" else arm.OPEN, wait=40)
        self.move(168, z=HEIGHT, wait=28)
        checks = []
        frame = rotation(-goal[2])
        self.move(200, check=lambda d: checks.append(seated(d, frame)))
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all() or len(checks) != 200:
            raise RuntimeError("Unstable rollout")
        return "slip" if not carried else "ok" if all(checks) else "unseated"


def fields(label, v):
    return {
        label + "_" + k: x for k, x in zip(("x", "y", "yaw"), v if v is not None else (None,) * 3)
    }


def run(
    m,
    robot,
    snapshot,
    renderer,
    index,
    spec,
    record=None,
    inspect=None,
    methods=METHODS,
    observe=None,
):
    domain, initial, drift, optics = spec
    goal = initial + drift

    def measure(d, stage):
        z = HEIGHT if stage == 0 else RELEASE
        if observe:
            rgb, delta = observe(d, stage, z)
        else:
            rgb = sensor(capture(m, d, renderer), optics, index, stage)
            delta = estimate(rgb, z)
        if inspect:
            inspect(rgb, delta)
        return delta

    first = Branch(m, robot, snapshot, initial)
    high = measure(first.d, 0)
    for method in methods:

        def save_frame(d, method=method):
            record(method, d)

        a = Branch(m, robot, snapshot, initial, save_frame if record else None)
        target = command(method, ZERO, high)
        permit = target is not None
        low = extra = None
        before = final = (None,) * 4
        if permit:
            a.move(120, pose=target, wait=40)
            a.move(168, z=RELEASE, slot=goal, wait=32)
            before = errors(a.d, goal)
            for stage in range(1, {"servo": 2, "retry": 3}.get(method, 1)):
                delta = measure(a.d, stage)
                if stage == 1:
                    low = delta
                else:
                    extra = delta
                new = command(method, a.pose, delta)
                permit = new is not None
                if not permit or (np.linalg.norm(delta[:2]) <= 0.35 and abs(delta[2]) <= 0.5):
                    break
                a.move(60, z=38, wait=20)
                a.move(120, pose=new, wait=40)
                a.move(60, z=RELEASE, wait=20)
                if not np.any(abs(delta) >= LIMIT):
                    break
        if permit:
            final = errors(a.d, goal)
            outcome = a.release(goal)
        else:
            outcome = "reject"
        yield dict(
            robot=robot,
            case=index,
            domain=domain,
            method=method,
            **fields("initial", initial),
            **fields("drift", drift),
            image_x=optics[0],
            image_y=optics[1],
            roll_deg=optics[2],
            noise=optics[3],
            **fields("high", high),
            **fields("low", low),
            **fields("command", a.pose),
            **(fields("extra", extra) if domain == "heldout" else {}),
            before_xy_mm=before[2],
            before_yaw_deg=before[3],
            dx_mm=final[0],
            dy_mm=final[1],
            xy_mm=final[2],
            yaw_deg=final[3],
            outcome=outcome,
            sim_s=a.d.time,
        )


def worker(args):
    robot, indices, domain = args
    m = model(robot)
    shot = pickup(m, robot)
    rows = []
    with mj.Renderer(m, 480, 640) as v:
        for i in indices:
            for spec in cases(i):
                if domain is None or domain == spec[0]:
                    try:
                        rows.extend(run(m, robot, shot, v, i, spec))
                    except Exception as e:
                        raise RuntimeError((robot, i, spec)) from e
    return rows


def summarize(rows):
    expected = {
        (robot, i, domain, method)
        for robot in ROBOTS
        for i in range(N)
        for domain in DOMAINS
        for method in METHODS
    }
    keys = {(r["robot"], int(r["case"]), r["domain"], r["method"]) for r in rows}
    if expected != keys or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate trials")
    for robot in ROBOTS:
        for domain in (*DOMAINS, "all"):
            for method in METHODS:
                g = [
                    r
                    for r in rows
                    if r["robot"] == robot
                    and domain in ("all", r["domain"])
                    and r["method"] == method
                ]
                ok = sum(r["outcome"] == "ok" for r in g)
                released = [r for r in g if r["xy_mm"] not in ("", None)]
                xy = np.array([float(r["xy_mm"]) for r in released])
                yaw = np.array([float(r["yaw_deg"]) for r in released])
                yield {
                    "robot": robot,
                    "domain": domain,
                    "method": method,
                    "n": len(g),
                    "ok": ok,
                    "success_pct": 100 * ok / len(g),
                    "reject": len(g) - len(released),
                    "slip": sum(r["outcome"] == "slip" for r in g),
                    "within": int(((xy <= 1) & (yaw <= 1)).sum()),
                    "mean_xy_mm": xy.mean() if len(xy) else None,
                    "mean_yaw_deg": yaw.mean() if len(yaw) else None,
                    "p95_xy_mm": np.quantile(xy, 0.95) if len(xy) else None,
                    "p95_yaw_deg": np.quantile(yaw, 0.95) if len(yaw) else None,
                    "avg_s": np.mean([float(r["sim_s"]) for r in g]),
                }


def read(name):
    import csv

    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def suite(jobs):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from study import save

    rows = []
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        tasks = [
            pool.submit(worker, (robot, range(i, N, jobs), None))
            for robot in ROBOTS
            for i in range(jobs)
        ]
        for task in as_completed(tasks):
            rows.extend(task.result())
            print(len(rows), "results", flush=True)
    rows.sort(
        key=lambda r: (r["robot"], r["case"], DOMAINS.index(r["domain"]), METHODS.index(r["method"]))
    )
    OUT.mkdir(exist_ok=True)
    rows = vision.clean(rows)
    summary = vision.clean(list(summarize(rows)))
    save(OUT / "runs.csv", rows)
    save(OUT / "scores.csv", summary)
    print((OUT / "scores.csv").read_text())


def friction_model(robot, mu):
    m = model(robot)
    wall_ids = (m.geom_bodyid == m.body("slot").id) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
    if wall_ids.sum() != 4:
        raise ValueError("Expected four socket walls")
    m.geom_friction[wall_ids, 0] = mu
    return m


def yaw_worker(args):
    robot, mu = args
    m = friction_model(robot, mu)
    shot = pickup(m, robot)
    rows = []
    with mj.Renderer(m, 480, 640) as v:
        for i, yaw in enumerate(range(-36, 37, 3)):
            spec = ("yaw", np.array([0.0, 0.0, yaw]), ZERO, (0, 0, 0.0, 0.0))
            rows.extend(
                dict(mu=mu, **row)
                for row in run(m, robot, shot, v, i, spec, methods=("xy", "pose", "servo"))
            )
    return rows


def sweep(jobs):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from study import save

    with ProcessPoolExecutor(min(4, jobs), mp_context=mp.get_context("spawn")) as pool:
        tasks = [(r, mu) for r in ROBOTS for mu in (0.5, 1.15)]
        rows = [row for group in pool.map(yaw_worker, tasks) for row in group]
    OUT.mkdir(exist_ok=True)
    save(OUT / "yaw.csv", vision.clean(rows))


def heldout(i):
    rng = np.random.default_rng([903, i])
    sign = (-1) ** i
    pose = np.array([rng.uniform(-14, 14), rng.uniform(-12, 12), sign * rng.uniform(16, 32)])
    drift = np.array([*rng.uniform(-6, 6, 2), sign * rng.uniform(3, 9)])
    optics = (*map(int, rng.integers(-12, 13, 2)), rng.uniform(-3, 3), 8.0)
    return "heldout", pose, drift, optics


def hold_worker(args):
    robot, start = args
    m = friction_model(robot, 1.15)
    shot = pickup(m, robot)
    with mj.Renderer(m, 480, 640) as v:
        return [
            r
            for i in range(start, 24, 4)
            for r in run(m, robot, shot, v, 100 + i, heldout(i), methods=("pose", "servo", "retry"))
        ]


def challenge(jobs):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from study import save

    tasks = [(r, start) for r in ROBOTS for start in range(4)]
    with ProcessPoolExecutor(min(8, jobs), mp_context=mp.get_context("spawn")) as pool:
        rows = [row for group in pool.map(hold_worker, tasks) for row in group]
    rows.sort(key=lambda r: (r["robot"], r["case"]))
    OUT.mkdir(exist_ok=True)
    save(OUT / "heldout.csv", vision.clean(rows))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6, choices=range(1, N + 1))
    parser.add_argument("--case", type=int, choices=range(N))
    parser.add_argument("--robot", choices=ROBOTS, default="so101")
    parser.add_argument("--domain", choices=DOMAINS, default="combined")
    parser.add_argument("--sweep", action="store_true", help="pure yaw and friction sweep")
    parser.add_argument("--heldout", action="store_true", help="fresh high friction scripts")
    args = parser.parse_args()
    if args.heldout and (args.sweep or args.case is not None):
        parser.error("--heldout runs a separate suite")
    if args.sweep and args.case is not None:
        parser.error("--sweep requires all angles")
    if args.heldout:
        challenge(args.jobs)
    elif args.sweep:
        sweep(args.jobs)
    elif args.case is None:
        suite(args.jobs)
    else:
        for row in vision.clean(worker((args.robot, [args.case], args.domain))):
            print(row)
