"""
Prints where the car thinks it is, twice a second: the EKF (wheels + gyro) next to the wheels alone.
    ./robocar26.sh ros2 run robocar26_localization pose_check
Tests: car still -> numbers stay put; turn the car by hand 90° left -> EKF heading +90 (wheels alone can't see it).
"""
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_of(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


class PoseCheck(Node):
    def __init__(self):
        super().__init__("pose_check")
        self.ekf = self.wheel = None
        self.create_subscription(Odometry, "odometry/filtered", lambda m: setattr(self, "ekf", m), 10)
        self.create_subscription(Odometry, "odom", lambda m: setattr(self, "wheel", m), 10)
        self.create_timer(0.5, self.show)

    def show(self):
        def fmt(m):
            if m is None:
                return "        (nothing yet)        "
            p = m.pose.pose.position
            return f"x {p.x:+6.2f} m  y {p.y:+6.2f} m  heading {yaw_of(m.pose.pose.orientation):+7.1f}°"
        print(f"EKF: {fmt(self.ekf)}   |   wheels only: {fmt(self.wheel)}", flush=True)


def main():
    rclpy.init()
    node = PoseCheck()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
