"""One outstanding sensor sample per simulation client, matched by ID and type."""
from array import array
import math
from time import monotonic, perf_counter_ns, time_ns

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray

from contact import ACTIONS
from ros_policy import COMMAND, QOS, RGB, TOUCH


class Link(Node):
    def __init__(self):
        super().__init__("scara_mujoco")
        self.rgb = self.create_publisher(Image, RGB, QOS)
        self.touch = self.create_publisher(Float64MultiArray, TOUCH, QOS)
        self.cmd = self.create_subscription(Float64MultiArray, COMMAND, self.on_command, QOS)
        self.pending = None
        self.reply = None
        self.stale = 0
        self.timings = []
        # Epoch microseconds are integer-exact in float64 and unique across restarts.
        self.seq = time_ns()//1000

    def wait_online(self):
        deadline = monotonic()+30
        while monotonic() < deadline:
            if (self.rgb.get_subscription_count() and self.touch.get_subscription_count()
                    and self.cmd.get_publisher_count()):
                return
            rclpy.spin_once(self, timeout_sec=.05)
        raise TimeoutError("No policy process found on this ROS domain")

    def on_command(self, msg):
        if len(msg.data)!=5 or tuple(msg.data[:2])!=self.pending:
            self.stale += 1
            return
        seq, kind, dx, conf, elapsed = msg.data
        if (not all(map(math.isfinite, msg.data)) or not 0 <= conf <= 1 or elapsed < 0
                or (kind==1 and dx not in ACTIONS)):
            raise ValueError("Malformed command, stopping simulation")
        self.reply = (dx, conf, elapsed)

    def request(self, pub, msg, kind, start):
        self.pending, self.reply = (self.seq, kind), None
        pub.publish(msg)
        deadline = monotonic()+2
        try:
            while self.reply is None:
                remaining = deadline-monotonic()
                if remaining <= 0:
                    raise TimeoutError("No matching ROS command, stopping before actuation")
                rclpy.spin_once(self, timeout_sec=remaining)
            rtt = (perf_counter_ns()-start)/1e6
            dx, conf, compute = self.reply
            self.timings.append(dict(sensor=("rgb","probe")[kind], dx_mm=dx,
                                     confidence=conf, policy_ms=compute, rtt_ms=rtt))
            return dx, conf
        finally:
            self.pending = None

    def camera(self, rgb):
        start = perf_counter_ns()
        self.seq = max(self.seq+1, time_ns()//1000)
        msg = Image(height=480, width=640, encoding="rgb8", step=1920)
        msg.header.frame_id = "inspect"
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(self.seq*1000, 10**9)
        msg.data = array("B", rgb.tobytes())
        return self.request(self.rgb, msg, 0, start)

    def probe(self, values):
        start = perf_counter_ns()
        self.seq = max(self.seq+1, time_ns()//1000)
        msg = Float64MultiArray(data=list(map(float, (self.seq,*values))))
        return self.request(self.touch, msg, 1, start)[0]
