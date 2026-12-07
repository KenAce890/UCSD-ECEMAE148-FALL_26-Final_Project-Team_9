"""
Simulated scenes through the real obstacle node (perception.yaml settings), no camera. Own ROS domain.
    ./robocar26.sh python3 /ws/tests/perception_sim_check.py

A depth camera is rendered (640x400, ray-cast) mounted 3 cm higher and tilted 3° further down than
robot.yaml says (a calibration error on purpose), looking at a flat floor, plus boxes and a model "person".
Checks: the floor alone is not an obstacle; the floor fit finds the real height/tilt; box distances, slow and
stop limits match the rules; things beside the path are ignored until the steering turns toward them; a model
person uses the person rules; when the model stops, the depth guard alone still stops the car.
"""
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

os.environ["ROS_DOMAIN_ID"] = "78"
import rclpy  # noqa: E402
from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Float32, String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

pfx = lambda p: subprocess.check_output(["ros2", "pkg", "prefix", p], text=True).strip()
cfg = pfx("robocar26_perception") + "/share/robocar26_perception/config/perception.yaml"
geo = yaml.safe_load(open(pfx("robocar26_bringup") + "/share/robocar26_bringup/config/robot.yaml"))
oc = yaml.safe_load(open(cfg))["obstacle_node"]["ros__parameters"]
BUMPER = geo["car"]["rear_axle_to_front_bumper"]
cam = geo["camera"]
proc = subprocess.Popen(["ros2", "run", "robocar26_perception", "obstacle_node", "--ros-args", "--params-file", cfg,
                         "-p", "view_port:=0"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

W, H, FX, CX, CY = 640, 400, 284.0, 320.0, 200.0
TRUE_Z, TRUE_PITCH = cam["z"] + 0.03, cam["pitch"] + math.radians(3)


def rot(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


OPT = rot(-math.pi / 2, 0, -math.pi / 2)            # oak -> optical (z forward, x right, y down)
u, v = np.meshgrid(np.arange(W), np.arange(H))
RAYS_OPT = np.stack([(u - CX) / FX, (v - CY) / FX, np.ones_like(u, float)], -1).reshape(-1, 3)


def render(boxes):
    """depth (mm) and box-id image for a floor + boxes [(x0, x1, y0, y1, height)] in base_link, true camera pose."""
    Rb = rot(cam["roll"], TRUE_PITCH, cam["yaw"]) @ OPT
    o = np.array([cam["x"], cam["y"], TRUE_Z])
    d = RAYS_OPT @ Rb.T
    t = np.full(len(d), np.inf)
    ids = np.zeros(len(d), np.uint8)
    down = d[:, 2] < -1e-6
    t[down] = -o[2] / d[down, 2]
    for k, (x0, x1, y0, y1, hgt) in enumerate(boxes, start=1):
        lo, hi = np.array([x0, y0, 0.0]), np.array([x1, y1, hgt])
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - o) / d, (hi - o) / d
        tn, tf = np.nanmax(np.minimum(a, b), 1), np.nanmin(np.maximum(a, b), 1)
        hit = (tn <= tf) & (tf > 0) & (tn < t)
        t[hit], ids[hit] = tn[hit], k
    z = t * RAYS_OPT[:, 2]                          # optical z = depth
    z[~np.isfinite(z) | (z > 10)] = 0
    return (z * 1000).astype(np.uint16).reshape(H, W), ids.reshape(H, W)


rclpy.init()
n = rclpy.create_node("perception_sim")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
pub_tf = n.create_publisher(TFMessage, "/tf_static", latched)
pub_info = n.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_depth = n.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
pub_det = n.create_publisher(Detection2DArray, "oak/nn/detections", 10)
pub_inst = n.create_publisher(Image, "oak/nn/instances", 10)
pub_cmd = n.create_publisher(AckermannDriveStamped, "ackermann_cmd", 10)
got = {"limit": [], "state": "", "floor": None}
n.create_subscription(Float32, "speed_limit", lambda m: got["limit"].append(m.data), 10)
n.create_subscription(String, "obstacles/state", lambda m: got.__setitem__("state", m.data), 10)
n.create_subscription(String, "obstacles/floor", lambda m: got.__setitem__("floor", json.loads(m.data)), 10)

# TF as robot.yaml says (nominal), not the true pose the depth is rendered with
tfs = []
for parent, child, xyz, rpy in (("base_link", "oak", (cam["x"], cam["y"], cam["z"]), (cam["roll"], cam["pitch"], cam["yaw"])),
                                ("oak", "oak_rgb_camera_optical_frame", (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2))):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
    r, p, y = rpy
    cy_, sy_, cp_, sp_, cr_, sr_ = math.cos(y / 2), math.sin(y / 2), math.cos(p / 2), math.sin(p / 2), math.cos(r / 2), math.sin(r / 2)
    t.transform.rotation.w = cr_ * cp_ * cy_ + sr_ * sp_ * sy_
    t.transform.rotation.x = sr_ * cp_ * cy_ - cr_ * sp_ * sy_
    t.transform.rotation.y = cr_ * sp_ * cy_ + sr_ * cp_ * sy_
    t.transform.rotation.z = cr_ * cp_ * sy_ - sr_ * sp_ * cy_
    tfs.append(t)
pub_tf.publish(TFMessage(transforms=tfs))
info = CameraInfo(width=W, height=H, k=[FX, 0.0, CX, 0.0, FX, CY, 0.0, 0.0, 1.0])


def run(boxes, secs=2.0, steer=0.0, person=None):
    """play the scene for `secs`; person = index (1-based) of the box the model calls a person."""
    depth, ids = render(boxes)
    got["limit"].clear()
    end = time.time() + secs
    while time.time() < end:
        stamp = n.get_clock().now().to_msg()
        info.header.stamp, info.header.frame_id = stamp, "oak_rgb_camera_optical_frame"
        pub_info.publish(info)
        img = Image(height=H, width=W, encoding="16UC1", step=W * 2, data=depth.tobytes())
        img.header = info.header
        pub_depth.publish(img)
        if person is not None:
            small = (ids == person).astype(np.uint8)
            import cv2
            small = cv2.resize(small, (416, 256), interpolation=cv2.INTER_NEAREST)
            arr = Detection2DArray()
            arr.header = info.header
            if small.any():
                ys, xs = np.nonzero(small)
                d = Detection2D(id="1")
                d.bbox.center.position.x, d.bbox.center.position.y = float(xs.mean() * W / 416), float(ys.mean() * H / 256)
                d.bbox.size_x, d.bbox.size_y = float(np.ptp(xs) * W / 416), float(np.ptp(ys) * H / 256)
                h = ObjectHypothesisWithPose()
                h.hypothesis.class_id, h.hypothesis.score = "person", 0.9
                d.results.append(h)
                arr.detections.append(d)
            pub_det.publish(arr)
            inst = Image(height=256, width=416, encoding="mono8", step=416, data=small.tobytes())
            inst.header = info.header
            pub_inst.publish(inst)
        c = AckermannDriveStamped()
        c.drive.steering_angle = float(steer)
        pub_cmd.publish(c)
        end_tick = time.time() + 1 / 15
        while time.time() < end_tick:
            rclpy.spin_once(n, timeout_sec=0.01)
    return got["limit"][-1] if got["limit"] else None


def limit_for(d, slow, stop):
    if d <= stop:
        return 0.0
    v = math.sqrt(2 * oc["decel"] * (d - stop))
    if d < slow:
        v = min(v, oc["creep_speed"] + (oc["slow_speed"] - oc["creep_speed"]) * (d - stop) / (slow - stop))
    return v


results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def box_at(bumper_d, y=0.0, w=0.16, h=0.25):
    x0 = BUMPER + bumper_d
    return (x0, x0 + 0.15, y - w / 2, y + w / 2, h)


try:
    time.sleep(3.0)
    lim = run([], 3.0)
    check("flat floor only", lim == 99.0, f"limit {lim} (99 = none), state '{got['state']}'")
    f = got["floor"] or {}
    check("floor fit finds the real camera height", abs(f.get("camera_height_m", 0) - TRUE_Z) < 0.015,
          f"{f.get('camera_height_m')} m (true {TRUE_Z:.3f}, robot.yaml {cam['z']})")
    check("floor fit finds the extra tilt", abs(f.get("pitch_error_deg", 0) - 3.0) < 1.0, f"{f.get('pitch_error_deg')}° (true 3°)")

    for d in (1.2, 0.30, 0.10):
        lim = run([box_at(d)])
        want = limit_for(d, oc["slow_m"], oc["stop_m"])
        tol = 0.06 if want > 0 else 0.0
        check(f"box {d:.2f} m ahead (depth guard)", lim is not None and abs(lim - want) <= tol + 1e-6,
              f"limit {lim:.3f} m/s (want {want:.3f}), state '{got['state']}'")

    side = box_at(0.30, y=0.40)
    lim = run([side])
    check("box 0.30 m ahead, 0.40 m to the left, driving straight", lim == 99.0, f"limit {lim} (beside the path)")
    lim = run([side], steer=0.33)
    check("same box, steering full left", lim is not None and lim < 1.0, f"limit {lim:.3f} m/s (now in the path), state '{got['state']}'")

    lim = run([box_at(0.50, h=0.5)], person=1)
    want = limit_for(0.50, oc["person_slow_m"], oc["person_stop_m"])
    check("model person 0.50 m ahead (person rules)", lim is not None and abs(lim - want) < 0.06 and "person" in got["state"],
          f"limit {lim:.3f} m/s (want {want:.3f}; an obstacle there would be {limit_for(0.5, oc['slow_m'], oc['stop_m']):.3f}), state '{got['state']}'")
    lim = run([box_at(0.25, h=0.5)], person=1)
    check("model person 0.25 m ahead -> stop", lim == 0.0, f"limit {lim}, state '{got['state']}'")
    lim = run([box_at(0.10)], secs=2.0)
    check("model stopped, box 0.10 m: depth guard alone stops", lim == 0.0 and "depth only" in got["state"], f"limit {lim}, state '{got['state']}'")
finally:
    os.killpg(proc.pid, signal.SIGINT)
    n.destroy_node()
    rclpy.try_shutdown()
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
