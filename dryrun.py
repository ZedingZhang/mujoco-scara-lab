"""Inspect one SO-101 run via ROS 2 JointState topics. Simulation only."""

import json
from time import monotonic

import numpy as np
import rclpy
from sensor_msgs.msg import JointState

from ros_link import Link
from so101 import DT, JOINTS, OUT, TICK, mj, model
from study import save
from transfer import cases, grasp, target
from vision import clean

TOPICS = ("/so101_sim/joint_targets", "/so101_sim/joint_states")
EXAMPLE = 30


def run(link):
    # A second node reads the actual messages. Match by simulation tick.
    listener = rclpy.create_node("so101_audit")
    received = ({}, {})
    publishers = []
    samples = []
    states = []
    m = model()

    def receive(msg, stream):
        t = msg.header.stamp
        ns = t.sec * 10**9 + t.nanosec
        if tuple(msg.name) != JOINTS or ns in stream:
            raise ValueError("Malformed or duplicate joint frame")
        stream[ns] = list(msg.position)

    for topic, store in zip(TOPICS, received):
        publishers.append(link.create_publisher(JointState, topic, 100))
        listener.create_subscription(JointState, topic, lambda msg, s=store: receive(msg, s), 100)
    deadline = monotonic() + 10
    while any(p.get_subscription_count() == 0 for p in publishers):
        if monotonic() > deadline:
            raise TimeoutError("Joint topic discovery")
        rclpy.spin_once(listener, timeout_sec=0.05)

    def record(d):
        ns = round(d.time * 1e9)
        if ns != (len(samples) + 1) * round(DT * 1e9):
            raise ValueError("Discontinuous simulation clock")
        q = TICK * np.rint(d.qpos[:6] / TICK)
        for p, values in zip(publishers, (d.ctrl, q)):
            msg = JointState(name=list(JOINTS), position=values.tolist())
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
            p.publish(msg)
        timeout = monotonic() + 2
        while any(ns not in buf for buf in received):
            if monotonic() > timeout:
                raise TimeoutError("Missing JointState feedback")
            rclpy.spin_once(listener, timeout_sec=0.05)
        row = {"sim_s": ns * 1e-9}
        for prefix, stream, values in zip(("cmd", "enc"), received, (d.ctrl, q)):
            if not np.array_equal(stream[ns], values):
                raise ValueError("Joint values changed in transit")
            row.update({f"{prefix}_{name}": v for name, v in zip(JOINTS, stream[ns])})
        samples.append(row)
        states.append((d.qpos.copy(), d.mocap_pos.copy()))

    try:
        with mj.Renderer(m, 480, 640) as renderer:
            scene = dict(cases())[EXAMPLE]
            rows, _ = target(grasp(m, record), renderer, scene, link, ("stepped",))
        info = dict(
            case=EXAMPLE,
            **clean(rows)[0],
            topics=TOPICS,
            verified_pairs=len(samples),
            nodes=sorted(link.get_node_names()),
            stale=link.stale,
            max_speed_rad_s=float(
                np.max(abs(np.diff([[r["cmd_" + n] for n in JOINTS] for r in samples], axis=0))) / DT
            ),
        )
        print(info)
        save(OUT / "joints.csv", clean(samples))
        (OUT / "dryrun.json").write_text(json.dumps(info, indent=2) + "\n")
        from plot_transfer import frames

        frames(m, states)
    finally:
        listener.destroy_node()


if __name__ == "__main__":
    rclpy.init()
    link = Link()
    try:
        link.wait_online()
        run(link)
    finally:
        link.destroy_node()
        rclpy.try_shutdown()
