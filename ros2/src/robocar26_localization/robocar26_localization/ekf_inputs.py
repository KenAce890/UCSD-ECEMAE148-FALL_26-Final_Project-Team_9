"""
Prepares the EKF's two inputs, with honest uncertainties (covariances):

  /odom (VESC wheel odometry)  -> /wheel/odom : forward speed, sideways speed = 0 (wheels don't slide much),
                                                turn rate from the steering (rough), uncertainty grows with speed
  /oak/imu/data (camera IMU)   -> /imu/yaw    : the car's turn rate from the gyro, in base_link
  /slam/odom (visual odometry) -> /vo/odom    : speeds seen by the camera; lost / implausible frames dropped,
                                                uncertainty never below a floor (RTAB-Map's own can be tiny)

The camera may be tilted or mounted at any angle: "up" is measured from gravity while the car stands still,
and the turn rate is the gyro's rotation about that up direction, so no mounting angles are needed.
The gyro's small constant error (bias) is measured at the start and re-measured whenever the car is stopped.
Until the first ~1 s standing still, /imu/yaw is not published (the EKF then uses the wheels alone).
"""
import math
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import String


class EkfInputs(Node):
    def __init__(self):
        super().__init__("ekf_inputs")
        self.gyro_std = self.declare_parameter("gyro_std", 0.01).value            # rad/s
        self.still_speed = self.declare_parameter("still_speed", 0.02).value      # m/s
        self.still_time = self.declare_parameter("still_time", 1.0).value         # s stopped before re-measuring
        self.calib_samples = int(self.declare_parameter("calib_samples", 100).value)
        # the camera IMU sends ~200-400 samples/s; the EKF (30 Hz, replaying its history for each late input) spent
        # ~13 % of the Nano on them (bench test 2026-12-07). Turn rate averaged and sent at this rate instead.
        self.imu_out_hz = self.declare_parameter("imu_out_hz", 50.0).value
        self._acc_rate, self._acc_n, self._last_out = 0.0, 0, None
        self.bias_rate = self.declare_parameter("bias_rate", 0.005).value         # how fast the bias follows when stopped
        self.vo_max_speed = self.declare_parameter("vo_max_speed", 3.0).value
        # speed from the visual odometry's own poses (stamps), not its twist: cuVSLAM's twist reads ~10% low
        # (smoothed), its poses are right. Over >= vo_pose_dt s; a pose jump (reset/relocalization) is skipped.
        self.vo_from_pose = self.declare_parameter("vo_speed_from_pose", True).value
        self.vo_pose_dt = self.declare_parameter("vo_pose_dt", 0.12).value
        self.vo_prev = None
        self.vo_ok = self.vo_lost = 0

        self.speed, self.speed_t = None, 0.0
        self.moving_t = time.monotonic()
        self.bias = None
        self.up = None
        self.calib = []

        self.wheel_pub = self.create_publisher(Odometry, "wheel/odom", 10)
        self.imu_pub = self.create_publisher(Imu, "imu/yaw", qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, "~/status", 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.create_subscription(Imu, "oak/imu/data", self.on_imu, qos_profile_sensor_data)
        self.vo_pub = self.create_publisher(Odometry, "vo/odom", 10)
        self.create_subscription(Odometry, "slam/odom", self.on_vo, 10)
        self.get_logger().info("keep the car still for a second to measure the gyro...")

    def still(self):
        now = time.monotonic()
        return self.speed is not None and now - self.speed_t < 0.5 and now - self.moving_t >= self.still_time

    def on_odom(self, msg):
        v = msg.twist.twist.linear.x
        w = msg.twist.twist.angular.z
        now = time.monotonic()
        self.speed, self.speed_t = v, now
        if abs(v) > self.still_speed:
            self.moving_t = now
        out = Odometry()
        out.header = msg.header
        out.child_frame_id = msg.child_frame_id or "base_link"
        out.pose = msg.pose
        out.twist.twist.linear.x = v
        out.twist.twist.linear.y = 0.0
        out.twist.twist.angular.z = w
        c = [0.0] * 36
        c[0] = (0.05 + 0.10 * abs(v)) ** 2      # forward speed
        c[7] = (0.02 + 0.05 * abs(v)) ** 2      # sideways speed (should be ~0)
        c[14] = c[21] = c[28] = 1e3              # z, roll rate, pitch rate: not measured
        c[35] = (0.10 + 0.30 * abs(w)) ** 2     # turn rate from steering: rough
        out.twist.covariance = c
        self.wheel_pub.publish(out)

    def on_vo(self, msg):
        t = msg.twist.twist
        cov = msg.pose.covariance[0]
        lost = cov >= 999 or (msg.pose.pose.orientation.w == 0 and msg.pose.pose.orientation.z == 0)   # RTAB-Map: null + 9999 when lost
        if lost or not np.isfinite([t.linear.x, t.linear.y, t.angular.z]).all() or math.hypot(t.linear.x, t.linear.y) > self.vo_max_speed:
            self.vo_lost += 1
            return
        if self.vo_from_pose:
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            prev, cur = self.vo_prev, (st, p.x, p.y, yaw)
            if prev is None or st <= prev[0] or st - prev[0] > 1.0:
                self.vo_prev = cur
                return
            dt = st - prev[0]
            if dt < self.vo_pose_dt:
                return                                  # wait for a long enough baseline (keeps noise down)
            self.vo_prev = cur
            dx, dy = p.x - prev[1], p.y - prev[2]
            dyaw = math.atan2(math.sin(yaw - prev[3]), math.cos(yaw - prev[3]))
            ym = prev[3] + dyaw / 2                     # heading halfway through: body-frame speed on a curve
            vx = (math.cos(ym) * dx + math.sin(ym) * dy) / dt
            vy = (-math.sin(ym) * dx + math.cos(ym) * dy) / dt
            if math.hypot(vx, vy) > self.vo_max_speed:
                self.vo_lost += 1
                return
            t.linear.x, t.linear.y, t.angular.z = vx, vy, dyaw / dt
            mid = st - dt / 2                           # it's the average speed over the interval: stamp its middle
            msg.header.stamp.sec, msg.header.stamp.nanosec = int(mid), int((mid % 1) * 1e9)
        self.vo_ok += 1
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "odom"
        out.child_frame_id = "base_link"
        out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.angular.z = t.linear.x, t.linear.y, t.angular.z
        v = abs(t.linear.x)
        c = [0.0] * 36
        c[0] = max(msg.twist.covariance[0], (0.03 + 0.05 * v) ** 2)
        c[7] = max(msg.twist.covariance[7], (0.03 + 0.05 * v) ** 2)
        c[14] = c[21] = c[28] = 1e3
        c[35] = max(msg.twist.covariance[35], (0.03 + 0.1 * abs(t.angular.z)) ** 2)
        out.twist.covariance = c
        self.vo_pub.publish(out)

    def on_imu(self, msg):
        g = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        if self.bias is None:
            if self.still():
                self.calib.append((g, a))
                if len(self.calib) >= self.calib_samples:
                    gs = np.array([c[0] for c in self.calib])
                    acc = np.array([c[1] for c in self.calib]).mean(0)
                    self.bias, self.up = gs.mean(0), acc / np.linalg.norm(acc)
                    self.get_logger().info(
                        f"gyro measured: bias {np.round(self.bias, 4)} rad/s, noise {gs.std(0).max():.4f} rad/s, "
                        f"gravity {np.linalg.norm(acc):.2f} m/s², up = {np.round(self.up, 3)} (camera frame)")
                    self.status_pub.publish(String(data="ready"))
            else:
                self.calib = []
            return
        if self.still():      # standing still: slowly re-measure bias and up
            k = self.bias_rate
            self.bias = (1 - k) * self.bias + k * g
            n = np.linalg.norm(a)
            if 8.0 < n < 11.5:
                self.up = (1 - k) * self.up + k * a / n
                self.up /= np.linalg.norm(self.up)
        yaw_rate = float(np.dot(self.up, g - self.bias))
        self._acc_rate += yaw_rate
        self._acc_n += 1
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.imu_out_hz > 0 and self._last_out is not None and t - self._last_out < 1.0 / self.imu_out_hz \
                and t >= self._last_out:
            return
        self._last_out = t
        yaw_rate = self._acc_rate / self._acc_n          # average since the last one sent
        self._acc_rate, self._acc_n = 0.0, 0
        out = Imu()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "base_link"
        out.orientation_covariance[0] = -1.0          # no orientation
        out.linear_acceleration_covariance[0] = -1.0  # no acceleration
        out.angular_velocity.z = yaw_rate
        out.angular_velocity_covariance = [1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, self.gyro_std ** 2]
        self.imu_pub.publish(out)


def main():
    rclpy.init()
    node = EkfInputs()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
