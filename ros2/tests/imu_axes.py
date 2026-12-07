"""
Measure how the OAK's IMU is turned relative to its color camera (this OAK has no IMU calibration stored, and
the board spec doesn't match it). VIGS-Fusion fuses IMU + camera and needs this. Once per camera, ~15 s.
    ./robocar26.sh car            (or just the camera), then:
    ./robocar26.sh python3 /ws/tests/imu_axes.py
  1. car on the floor, level, don't touch it (3 s)
  2. tip it forward onto its front bumper (camera looking down at the floor, 30-90°) and hold still (3 s)
Gravity seen level = the camera's "up"; gravity seen tipped = up turned toward the camera's forward. Two
directions fix all three axes. The result (snapped to the nearest 90° layout, since the chip sits square on the
board) goes into src/robocar26_perception/config/perception.yaml (imu_to_camera); then ./robocar26.sh build.
Assumes the camera is mounted as robot.yaml says (pitch).
"""
import math
import os
import re
import sys
import time

import numpy as np
import rclpy
import yaml
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

WS = "/ws" if os.path.isdir("/ws/src") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PERCEPTION = os.path.join(WS, "src/robocar26_perception/config/perception.yaml")
ROBOT = os.path.join(WS, "src/robocar26_bringup/config/robot.yaml")

rclpy.init()
n = rclpy.create_node("imu_axes")
buf = []
n.create_subscription(Imu, "/oak/imu/data", lambda m: buf.append((time.monotonic(), np.array(
    [m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z]),
    np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z]))), qos_profile_sensor_data)


def spin(sec):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.05)


def still_gravity(sec=2.0, timeout=30.0):
    """mean accel over a still window (gyro quiet, accel ~ g)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        spin(0.25)
        w = [b for b in buf if b[0] > time.monotonic() - sec]
        if len(w) > 20 and w[-1][0] - w[0][0] > 0.8 * sec:
            a = np.array([x[1] for x in w])
            g = np.array([x[2] for x in w])
            if np.linalg.norm(g, axis=1).max() < 0.08 and abs(np.linalg.norm(a.mean(0)) - 9.8) < 0.6 and a.std(0).max() < 0.15:
                return a.mean(0)
    return None


def pitch_of_robot():
    try:
        y = yaml.safe_load(open(ROBOT))
        flat = {}

        def walk(d):
            for k, v in d.items():
                walk(v) if isinstance(v, dict) else flat.setdefault(k, v)
        walk(y)
        return float(flat.get("pitch", 0.0))
    except Exception:  # noqa: BLE001
        return 0.0


spin(1.0)
if len(buf) < 10:
    sys.exit("no /oak/imu/data: start the camera first (./robocar26.sh car)")
print("1) car level on the floor, hands off ...", flush=True)
u0 = still_gravity(3.0)
if u0 is None:
    sys.exit("never still for 3 s")
print(f"   gravity (IMU axes): {np.round(u0, 2)}")
print("2) now tip it forward onto the front bumper (camera looking down) and hold still ...", flush=True)
u1 = None
t0 = time.monotonic()
while time.monotonic() - t0 < 240:
    g = still_gravity(2.0, timeout=5.0)
    if g is not None:
        ang = math.degrees(math.acos(np.clip(np.dot(g, u0) / np.linalg.norm(g) / np.linalg.norm(u0), -1, 1)))
        if ang > 25:
            u1 = g
            break
if u1 is None:
    sys.exit("didn't see it tipped forward (>25°) and still")
theta = math.acos(np.clip(np.dot(u0, u1) / np.linalg.norm(u0) / np.linalg.norm(u1), -1, 1))
print(f"   gravity tipped: {np.round(u1, 2)} ({math.degrees(theta):.0f}° from level)")

# "up" in the optical frame (x right, y down, z forward), camera pitched down by p (robot.yaml): level ->
# up = (0, -cos p, -sin p)... then tipped forward by theta more: pitch p + theta
p = pitch_of_robot()
c0 = np.array([0.0, -math.cos(p), -math.sin(p)])
c1 = np.array([0.0, -math.cos(p + theta), -math.sin(p + theta)])
a0, a1 = u0 / np.linalg.norm(u0), u1 / np.linalg.norm(u1)
# Wahba: R (imu -> camera) best mapping a_i onto c_i, with the cross product as a third pair
A = np.stack([a0, a1, np.cross(a0, a1) / np.linalg.norm(np.cross(a0, a1))])
C = np.stack([c0, c1, np.cross(c0, c1) / np.linalg.norm(np.cross(c0, c1))])
U, _, Vt = np.linalg.svd(C.T @ A)
R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
# snap to the nearest signed permutation (the IMU chip sits square on the board)
S = np.zeros((3, 3))
for i in range(3):
    j = int(np.argmax(np.abs(R[i])))
    S[i, j] = np.sign(R[i, j])
ok_perm = abs(np.linalg.det(S) - 1) < 1e-6 and sorted(np.argmax(np.abs(S), 1)) == [0, 1, 2]
off = math.degrees(math.acos(np.clip((np.trace(S.T @ R) - 1) / 2, -1, 1))) if ok_perm else 999
print(f"   measured rotation is {off:.1f}° from the nearest square layout")
Rf = S if ok_perm and off < 12 else R
res = [math.degrees(math.acos(np.clip(np.dot(Rf @ a, c), -1, 1))) for a, c in ((a0, c0), (a1, c1))]
print(f"   check: gravity level / tipped land {res[0]:.1f}° / {res[1]:.1f}° from where the camera expects them")
names = ["right", "down", "forward"]
for k, ax in enumerate("xyz"):
    j = int(np.argmax(np.abs(Rf[:, k])))
    print(f"   IMU {ax} = camera {'-' if Rf[j, k] < 0 else '+'}{names[j]}")
if max(res) > 10:
    sys.exit("residual > 10°: try again, tipping straight forward (not sideways)")
vals = ", ".join(f"{x:.4f}" if Rf is R else f"{x:.1f}" for x in Rf.flatten())
txt = open(PERCEPTION).read()
new, k = re.subn(r"imu_to_camera: \[[^\]]*\]", f"imu_to_camera: [{vals}]", txt)
if k != 1:
    sys.exit(f"couldn't find imu_to_camera in {PERCEPTION}; put this there: [{vals}]")
open(PERCEPTION, "w").write(new)
print(f"saved to {PERCEPTION}: imu_to_camera: [{vals}]\nnow: ./robocar26.sh build, and restart the car stack")
rclpy.try_shutdown()
