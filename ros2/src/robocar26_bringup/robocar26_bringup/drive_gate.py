"""
Safety gate: the only node that talks to the motor and steering.

Every drive command (gamepad, autopilot, MPC later) goes through ackermann_mux and then this gate:

    gamepad  -> drive_teleop ┐
    autopilot-> drive_auto   ┴-> ackermann_mux -> ackermann_cmd_mux -> [drive_gate] -> ackermann_cmd -> VESC

The gate sends a command to the VESC 50 times a second, always:
  - no fresh command for cmd_timeout (0.25 s)  -> speed 0, wheels straight (gamepad off, node crashed, ...)
  - e-stop (topic /estop, Bool; gamepad B = stop, START = resume)   -> speed 0 until resumed
  - speed limit (topic /speed_limit, Float32 m/s, from the obstacle node). With require_speed_limit (set when
    perception runs, car.launch.py) a missing/stale limit means NO forward driving (the obstacle check is down);
    reverse stays allowed. Without it, a stale limit is ignored (base alone, e.g. calibration).
  - hard caps: max_speed forward, max_reverse backward, max_steer either way

state on /drive_gate/state (String) whenever it changes.
"""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String


class DriveGate(Node):
    def __init__(self):
        super().__init__("drive_gate")
        self.max_speed = self.declare_parameter("max_speed", 1.0).value          # m/s forward
        self.max_reverse = self.declare_parameter("max_reverse", 0.5).value      # m/s backward
        self.max_steer = self.declare_parameter("max_steer", 0.33).value         # rad either way
        self.cmd_timeout = self.declare_parameter("cmd_timeout", 0.25).value     # s
        self.limit_timeout = self.declare_parameter("limit_timeout", 0.5).value  # s
        self.require_limit = self.declare_parameter("require_speed_limit", False).value
        # the motor stalls below ~0.2 m/s: an obstacle slow-down never goes below this (0 still stops)
        self.min_speed = self.declare_parameter("min_speed", 0.3).value
        rate = self.declare_parameter("rate", 50.0).value

        self.cmd, self.cmd_t = None, 0.0
        self.limit, self.limit_t = None, 0.0
        self.estop = False
        self.state = ""

        self.create_subscription(AckermannDriveStamped, "ackermann_cmd_mux", self.on_cmd, 10)
        self.create_subscription(Bool, "estop", self.on_estop, 10)
        self.create_subscription(Float32, "speed_limit", self.on_limit, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, "ackermann_cmd", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)   # late listeners get the current state
        self.state_pub = self.create_publisher(String, "~/state", latched)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            f"drive gate: max {self.max_speed} m/s forward, {self.max_reverse} m/s back, "
            f"steer ±{math.degrees(self.max_steer):.0f}°, stop after {self.cmd_timeout} s without commands")

    def on_cmd(self, msg):
        self.cmd, self.cmd_t = msg, time.monotonic()

    def on_estop(self, msg):
        if msg.data != self.estop:
            self.get_logger().warn("E-STOP" if msg.data else "e-stop released")
        self.estop = msg.data

    def on_limit(self, msg):
        self.limit, self.limit_t = max(0.0, float(msg.data)), time.monotonic()

    def tick(self):
        now = time.monotonic()
        out = AckermannDriveStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        if self.cmd is None or now - self.cmd_t > self.cmd_timeout:
            state = "idle (no commands)"
        else:
            d = self.cmd.drive
            steer = max(-self.max_steer, min(self.max_steer, d.steering_angle))
            speed = max(-self.max_reverse, min(self.max_speed, d.speed))
            state = "driving"
            fresh = self.limit is not None and now - self.limit_t <= self.limit_timeout
            if fresh and speed > self.limit:
                lim = self.limit if self.limit <= 0.0 else min(speed, max(self.limit, self.min_speed))
                speed, state = lim, f"limited to {lim:.2f} m/s"
            elif not fresh and self.require_limit and speed > 0.0:
                speed, state = 0.0, "no obstacle check (perception down): forward blocked"
            if self.estop:
                speed, state = 0.0, "E-STOP (press START to resume)"
            out.drive.steering_angle = float(steer)
            out.drive.speed = float(speed)
        self.pub.publish(out)
        if state != self.state:
            self.state = state
            self.state_pub.publish(String(data=state))


def main():
    rclpy.init()
    node = DriveGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # last word to the motor: stop (if ROS is still up; on Ctrl+C it may already be shut down, and the
        # VESC driver stops on its own when commands stop coming)
        try:
            node.pub.publish(AckermannDriveStamped())
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
