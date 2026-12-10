"""
Simulated drive through the real localization nodes (ekf_inputs + EKF with ekf.yaml), no hardware.
Runs in its own ROS domain, so it can run next to the live car stack.
    ./robocar26.sh python3 /ws/tests/ekf_sim_check.py
    EKF_INPUTS_PKG=robocar26_ekf_inputs ... (the C++ port of ekf_inputs; default: the Python node)

Fake sensors, made harder than the real ones on purpose:
  camera IMU mounted sideways (its x axis points down) and tilted 4°, gyro bias, gyro + accel noise,
  sideways (centripetal) acceleration while turning;
  wheel odometry with 2% speed noise and a turn rate from steering that is 15% wrong.
Drive: stand 3 s, one full circle of radius 1 m at 0.5 m/s (12.6 s), stand 2 s.
Expect: halfway the car is at (0, 2) heading 180°, at the end back at (0, 0) heading 0°.
"""
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

os.environ["ROS_DOMAIN_ID"] = "77"
import rclpy  # noqa: E402  (after choosing the domain)
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

# EKF_INPUTS_PKG=robocar26_ekf_inputs runs the same check on the C++ port
EKF_INPUTS_PKG = os.environ.get("EKF_INPUTS_PKG", "robocar26_localization")
ekf_yaml = subprocess.check_output(["ros2", "pkg", "prefix", "robocar26_localization"], text=True).strip() + \
    "/share/robocar26_localization/config/ekf.yaml"
procs = [subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for cmd in (
    ["ros2", "run", EKF_INPUTS_PKG, "ekf_inputs", "--ros-args", "--params-file", ekf_yaml,
     "-p", "calib_samples:=100"],  # the car parks 5 s (2000 samples); this drive stands 3 s
    ["ros2", "run", "robot_localization", "ekf_node", "--ros-args", "--params-file", ekf_yaml, "-r", "__node:=ekf_filter_node"],
)]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


R = rot_x(math.radians(4)) @ rot_y(math.radians(-90))     # base_link vector -> IMU frame vector
BIAS = np.array([0.003, -0.002, 0.004])
rng = np.random.default_rng(1)
V, W = 0.5, 0.5
STILL1, CIRCLE, STILL2 = 3.0, 2 * math.pi / W, 2.0


class Sim(Node):
    def __init__(self):
        super().__init__("ekf_sim")
        self.odom = self.create_publisher(Odometry, "odom", 10)
        self.imu = self.create_publisher(Imu, "oak/imu/data", qos_profile_sensor_data)
        self.out = []
        self.create_subscription(Odometry, "odometry/filtered", lambda m: self.out.append((time.monotonic(), m)), 50)


def yaw_of(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def pose_at(sim, t):
    best = min(sim.out, key=lambda o: abs(o[0] - t))
    p = best[1].pose.pose
    return p.position.x, p.position.y, yaw_of(p.orientation)


rclpy.init()
sim = Sim()
time.sleep(4.0)                     # let the nodes start
results = []
try:
    t0 = time.monotonic()
    k = 0
    while True:
        t = time.monotonic() - t0
        if t > STILL1 + CIRCLE + STILL2:
            break
        moving = STILL1 <= t < STILL1 + CIRCLE
        v, w = (V, W) if moving else (0.0, 0.0)
        stamp = sim.get_clock().now().to_msg()
        gyro = R @ np.array([0, 0, w]) + BIAS + rng.normal(0, 0.007, 3)
        acc = R @ np.array([0, v * w, 9.81]) + rng.normal(0, 0.05, 3)
        m = Imu(); m.header.stamp = stamp; m.header.frame_id = "oak_imu_frame"
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, acc)
        sim.imu.publish(m)
        if k % 2 == 0:
            o = Odometry(); o.header.stamp = stamp; o.header.frame_id = "odom"; o.child_frame_id = "base_link"
            o.twist.twist.linear.x = float(v * (1 + rng.normal(0, 0.02))) if moving else 0.0
            o.twist.twist.angular.z = float(w * 1.15 + rng.normal(0, 0.02)) if moving else 0.0
            sim.odom.publish(o)
        k += 1
        rclpy.spin_once(sim, timeout_sec=0)
        time.sleep(max(0.0, t0 + k * 0.01 - time.monotonic()))
    end = time.monotonic()
    for _ in range(20):
        rclpy.spin_once(sim, timeout_sec=0.02)

    def check(name, got, want, tol_m, tol_deg):
        dpos = math.hypot(got[0] - want[0], got[1] - want[1])
        dyaw = abs((got[2] - want[2] + 180) % 360 - 180)
        ok = dpos <= tol_m and dyaw <= tol_deg
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: ({got[0]:+.2f}, {got[1]:+.2f}) m heading {got[2]:+.1f}°  "
              f"(want ({want[0]:+.1f}, {want[1]:+.1f}) {want[2]:+.0f}°; off by {dpos:.2f} m, {dyaw:.1f}°)")

    ok = len(sim.out) > 100
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  EKF answered {len(sim.out)} times")
    if ok:
        check("before driving", pose_at(sim, t0 + STILL1 - 0.1), (0, 0, 0), 0.02, 0.5)
        check("quarter circle", pose_at(sim, t0 + STILL1 + CIRCLE / 4), (1, 1, 90), 0.15, 5)
        check("half circle", pose_at(sim, t0 + STILL1 + CIRCLE / 2), (0, 2, 180), 0.2, 5)
        check("full circle, stopped", pose_at(sim, end - 0.1), (0, 0, 0), 0.25, 5)
finally:
    for pr in procs:
        os.killpg(pr.pid, signal.SIGINT)
    sim.destroy_node()
    rclpy.try_shutdown()
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
