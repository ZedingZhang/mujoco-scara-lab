"""ROS 2 policy process. Publishes residual commands, never receives MuJoCo state."""
import math
from time import perf_counter_ns

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from contact import ACTIONS, action, load_actor, observe
from hybrid import choose, estimates, frozen, policies

RGB = "/scara_sim/rgb"
TOUCH = "/scara_sim/probe"
COMMAND = "/scara_sim/residual"
QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


def stamp_id(msg):
    return msg.header.stamp.sec*10**6 + msg.header.stamp.nanosec//1000


def vision_command(rgb, net, table):
    _, delta, confidence = choose(estimates(rgb, net), "hybrid", table)
    return delta, confidence


def touch_command(values, weights):
    mode, left, right, z, prev_diff, prev_dx, stage = values
    if (mode not in (0, 1) or stage not in (0, 1, 2) or not all(map(math.isfinite, values))):
        raise ValueError("Invalid probe sample")
    if max(left, right) < .5:
        return 0.
    obs = observe(left, right, z, prev_diff, prev_dx, stage)
    return float(ACTIONS[action("ppo" if mode else "adaptive", obs, weights)])


class Policy(Node):
    def __init__(self):
        super().__init__("scara_policy")
        self.net = policies(["aug"])["aug"]
        self.cal = frozen()
        self.actor = load_actor()
        self.pub = self.create_publisher(Float64MultiArray, COMMAND, QOS)
        self.create_subscription(Image, RGB, self.camera, QOS)
        self.create_subscription(Float64MultiArray, TOUCH, self.probe, QOS)

    def reply(self, seq, kind, dx, confidence, start):
        ms = (perf_counter_ns()-start)/1e6
        self.pub.publish(Float64MultiArray(data=list(map(float, [seq, kind, dx, confidence, ms]))))

    def camera(self, msg):
        start = perf_counter_ns()
        if (msg.encoding, msg.width, msg.height, msg.step, len(msg.data)) != (
                "rgb8", 640, 480, 1920, 640*480*3):
            self.get_logger().error("Malformed RGB sample")
            return
        rgb = np.frombuffer(msg.data, np.uint8).reshape(480,640,3)
        dx, confidence = vision_command(rgb, self.net, self.cal)
        self.reply(stamp_id(msg), 0, dx, confidence, start)

    def probe(self, msg):
        start = perf_counter_ns()
        try:
            seq, *values = msg.data
            dx = touch_command(values, self.actor)
        except ValueError:
            self.get_logger().error("Malformed probe sample")
            return
        self.reply(seq, 1, dx, 1., start)


if __name__ == "__main__":
    rclpy.init()
    node = Policy()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
