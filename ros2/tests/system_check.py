"""
Live check of the whole running stack on the car (every feature built so far). Start first:
    ./robocar26.sh car joy:=false          (usb:=2 until the USB 3 cable)
then:
    ./robocar26.sh python3 /ws/tests/system_check.py

Checks: every node is up; the camera's color and depth are the same size, aligned, attached to base_link where
robot.yaml says, at the frame rate its USB link allows, with real content; each topic arrives at its rate and is fresh (timestamps match the Jetson clock);
one TF owner for odom -> base_link (the EKF); idle = speed 0; the command path mux -> gate -> VESC
converts steering and speed with the car.yaml numbers; e-stop reaches the VESC.
It only sends a speed command when the drive battery is OFF (VESC under-voltage), so the car can't move;
steering is commanded only with speed 0 (the wheels turn in place).
"""
import math
import os
import subprocess
import sys
import time

import rclpy
import glob
import json

import numpy as np
import yaml
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import Buffer, TransformListener
from std_msgs.msg import Bool, Float32, Float64, String
from vision_msgs.msg import Detection2DArray
from tf2_msgs.msg import TFMessage
from vesc_msgs.msg import VescStateStamped

share = subprocess.check_output(["ros2", "pkg", "prefix", "robocar26_bringup"], text=True).strip() + "/share/robocar26_bringup"
car = yaml.safe_load(open(f"{share}/config/car.yaml"))
a2v = car["ackermann_to_vesc_node"]["ros__parameters"]
mount = yaml.safe_load(open(f"{share}/config/robot.yaml"))["camera"]


def oak_usb_speed():
    for d in glob.glob("/sys/bus/usb/devices/*"):
        try:
            if open(f"{d}/idVendor").read().strip() == "03e7":
                return int(open(f"{d}/speed").read().strip())
        except (OSError, ValueError):
            pass
    return None


USB = oak_usb_speed()
CAM_MIN = 25 if USB and USB >= 5000 else 12

TOPICS = {  # topic: (type, min rate, max rate, qos)
    "/sensors/core": (VescStateStamped, 40, 60, 10),
    "/ackermann_cmd": (AckermannDriveStamped, 40, 60, 10),
    "/odom": (Odometry, 40, 60, 10),
    "/wheel/odom": (Odometry, 40, 60, 10),
    "/oak/imu/data": (Imu, 60, 450, qos_profile_sensor_data),
    "/imu/yaw": (Imu, 60, 450, qos_profile_sensor_data),
    "/odometry/filtered": (Odometry, 25, 36, 10),
    # camera: rates and ages from the small camera_info messages (same timestamps as the images), so this
    # Python checker doesn't fall behind decoding two raw video streams; one image of each is grabbed later
    "/oak/rgb/camera_info": (CameraInfo, CAM_MIN, 35, qos_profile_sensor_data),
    "/oak/stereo/camera_info": (CameraInfo, CAM_MIN, 35, qos_profile_sensor_data),
    "/oak/nn/detections": (Detection2DArray, 5, 35, 10),         # obstacle model on the camera
    "/speed_limit": (Float32, CAM_MIN - 2, 35, 10),             # obstacle node, every depth frame
    "/slam/odom": (Odometry, 6, 35, 10),                        # visual odometry: cuVSLAM ~15/s (RTAB-Map CPU ~4-8/s)
}
NODES = ["vesc_driver_node", "ackermann_to_vesc_node", "vesc_to_odom_node", "ackermann_mux", "drive_gate",
         "oak", "ekf_inputs", "ekf_filter_node", "obstacle_node", "rgbd_sync", "visual_slam|rgbd_odometry", "rtabmap",
         "costmap_node", "planner", "lap_recorder"]

results = []


def report(ok, text):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {text}", flush=True)


class Probe(Node):
    def __init__(self):
        super().__init__("system_check")
        self.msgs = {t: [] for t in TOPICS}
        for t, (typ, _, _, qos) in TOPICS.items():
            self.create_subscription(typ, t, lambda m, t=t: self.msgs[t].append((time.time(), m)), qos)
        self.tf_parents = {}
        self.create_subscription(TFMessage, "/tf", self.on_tf, 50)
        self.servo, self.erpm = [], []
        self.create_subscription(Float64, "/commands/servo/position", lambda m: self.servo.append((time.time(), m.data)), 50)
        self.create_subscription(Float64, "/commands/motor/speed", lambda m: self.erpm.append((time.time(), m.data)), 50)
        self.auto = self.create_publisher(AckermannDriveStamped, "/drive_auto", 10)
        self.estop = self.create_publisher(Bool, "/estop", 10)

    def on_tf(self, msg):
        for t in msg.transforms:
            self.tf_parents.setdefault(t.child_frame_id, set()).add(t.header.frame_id)

    def spin_for(self, secs, every=None):
        end = time.time() + secs
        while time.time() < end:
            if every:
                every()
            rclpy.spin_once(self, timeout_sec=0.02)

    def send(self, speed, steer, secs):
        def pub():
            m = AckermannDriveStamped(); m.drive.speed = float(speed); m.drive.steering_angle = float(steer)
            self.auto.publish(m)
        self.spin_for(secs, pub)


rclpy.init()
p = Probe()

print("== nodes")
time.sleep(1.0)
names = set()
for _ in range(10):
    names |= {n for n, _ in p.get_node_names_and_namespaces()}
    p.spin_for(0.3)
for n in NODES:                                   # a|b: either one (cuVSLAM or RTAB-Map visual odometry)
    hit = [x for x in n.split("|") if x in names]
    report(bool(hit), f"node {hit[0] if hit else n}")

print("== rates and freshness (5 s)")
for t in TOPICS:
    p.msgs[t].clear()
p.spin_for(5.0)
for t, (_, lo, hi, _) in TOPICS.items():
    m = p.msgs[t]
    rate = len(m) / 5.0
    report(lo <= rate <= hi, f"{t}: {rate:.0f}/s (want {lo}-{hi})")
    stamped = [(rx, x.header.stamp.sec + x.header.stamp.nanosec * 1e-9) for rx, x in m if hasattr(x, "header")]
    if stamped:
        age = sorted(rx - st for rx, st in stamped)[len(stamped) // 2]
        hint = ""
        if t.startswith("/oak/rgb") and age >= 0.15 and USB and USB < 5000:
            hint = "  <- camera on USB 2 with the USB 3 profile: run `car usb:=2`, or plug in the USB 3 cable"
        max_age = 0.3 if t == "/slam/odom" else 0.15
        report(-0.05 < age < max_age, f"{t}: timestamps {age * 1000:+.0f} ms behind the Jetson clock (want 0-{max_age * 1000:.0f}){hint}")

print(f"== camera (USB {USB or '?'} Mb/s: {'USB 3' if USB and USB >= 5000 else 'USB 2, expect lower rates'})")
grab = {}
subs = [p.create_subscription(Image, t, lambda m, t=t: grab.setdefault(t, m), qos_profile_sensor_data)
        for t in ("/oak/rgb/image_raw", "/oak/stereo/image_raw")]
end = time.time() + 5
while len(grab) < 2 and time.time() < end:
    rclpy.spin_once(p, timeout_sec=0.05)
for sub in subs:
    p.destroy_subscription(sub)
if len(grab) < 2:
    report(False, f"no camera images (got {list(grab)})")
    sys.exit(1)
rgb, dep = grab["/oak/rgb/image_raw"], grab["/oak/stereo/image_raw"]
info = p.msgs["/oak/rgb/camera_info"][-1][1]
report((rgb.width, rgb.height) == (dep.width, dep.height), f"color {rgb.width}x{rgb.height} and depth {dep.width}x{dep.height} same size")
report(rgb.header.frame_id == dep.header.frame_id == info.header.frame_id,
       f"color, depth, calibration in one frame: {rgb.header.frame_id} (depth aligned to color)")
report(info.k[0] > 100 and info.k[4] > 100, f"calibration: fx {info.k[0]:.1f}, fy {info.k[4]:.1f}, cx {info.k[2]:.1f}, cy {info.k[5]:.1f}")
img = np.frombuffer(rgb.data, np.uint8)
report(5 < img.mean() < 250 and img.std() > 5, f"color has content: brightness {img.mean():.0f}, contrast {img.std():.0f}")
d = np.frombuffer(dep.data, np.uint16)
valid = d[d > 0]
report(dep.encoding == "16UC1" and valid.size > 0.4 * d.size,
       f"depth {dep.encoding}: {100 * valid.size / d.size:.0f}% valid, median {np.median(valid) / 1000 if valid.size else 0:.2f} m (want > 40% valid)")
def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


dstamps = [stamp(m) for _, m in p.msgs["/oak/stereo/camera_info"]]
pair = sorted(min(abs(stamp(m) - d) for d in dstamps) for _, m in p.msgs["/oak/rgb/camera_info"][-30:]) if dstamps else []
report(bool(pair) and pair[len(pair) // 2] < 0.017,
       f"each color frame has a depth frame {pair[len(pair) // 2] * 1000:.1f} ms apart (want < 17 = half a frame; not hardware-synced)")
tfbuf = Buffer(); TransformListener(tfbuf, p); p.spin_for(1.5)
try:
    tr = tfbuf.lookup_transform("base_link", rgb.header.frame_id, rclpy.time.Time()).transform.translation
    want = (mount["x"], mount["y"], mount["z"])
    err = math.dist((tr.x, tr.y, tr.z), want)
    report(err < 0.05, f"camera on the car at ({tr.x:.3f}, {tr.y:.3f}, {tr.z:.3f}) m from base_link (robot.yaml {want}; lens offset {err * 100:.1f} cm)")
except Exception as e:  # noqa: BLE001
    report(False, f"no TF base_link -> {rgb.header.frame_id}: {e}")

print("== perception")
status = {}
st_sub = p.create_subscription(String, "/oak/status", lambda m: status.update(json.loads(m.data)), 10)
floor = {}
fl_sub = p.create_subscription(String, "/obstacles/floor", lambda m: floor.update(json.loads(m.data)), 10)
p.spin_for(2.5)
report(bool(status), f"camera status: {status}")
report(status.get("chip_temp_c") is None or status["chip_temp_c"] < 85, f"camera chip {status.get('chip_temp_c')} °C (want < 85)")
report(bool(floor) and 0.05 < floor.get("camera_height_m", 0) < 0.5,
       f"floor seen in the depth: camera {floor.get('camera_height_m')} m above it, tilt off by {floor.get('pitch_error_deg')}° (robot.yaml z {mount['z']})")
lims = [m.data for _, m in p.msgs["/speed_limit"][-10:]]
report(bool(lims) and all(x >= 0 for x in lims), f"speed limit now {lims[-1] if lims else None:.2f} m/s (99 = clear)")
from rclpy.parameter_client import AsyncParameterClient
pc = AsyncParameterClient(p, "drive_gate")
fut = pc.get_parameters(["require_speed_limit"])
rclpy.spin_until_future_complete(p, fut, timeout_sec=3.0)
req = fut.result().values[0].bool_value if fut.done() and fut.result() else None
report(req is True, f"gate requires the obstacle check for forward driving: {req}")

print("== SLAM")
vo = [m for _, m in p.msgs["/slam/odom"]]
lost = sum(m.pose.covariance[0] >= 999 for m in vo)
report(bool(vo) and lost <= 0.2 * len(vo), f"visual odometry tracking: {len(vo) - lost} of {len(vo)} frames matched")
from rtabmap_msgs.msg import Info
slam = {"info": 0, "vo": 0}
s1 = p.create_subscription(Info, "/slam/info", lambda m: slam.__setitem__("info", slam["info"] + 1), 10)
s2 = p.create_subscription(Odometry, "/vo/odom", lambda m: slam.__setitem__("vo", slam["vo"] + 1), 10)
p.spin_for(3.0)
report(slam["vo"] >= 3 * 5, f"EKF gets visual odometry: /vo/odom {slam['vo'] / 3:.0f}/s")
report(slam["info"] >= 2, f"RTAB-Map working: {slam['info']} updates in 3 s")
report(p.tf_parents.get("odom") == {"map"}, f"odom's parent on /tf: {p.tf_parents.get('odom') or 'none'} (want map, from RTAB-Map)")
report(os.path.exists("/data/maps/rtabmap.db"), "map database /data/maps/rtabmap.db (= /mnt/t7/robocar/maps on the Jetson)")

print("== costmap + planner")
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
nav = {"grids": 0, "grid": None, "status": None, "auto": [], "pstate": []}
def on_grid(m):
    nav["grids"] += 1
    nav["grid"] = m
s3 = p.create_subscription(OccupancyGrid, "/costmap/local", on_grid, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
s4 = p.create_subscription(String, "/costmap/status", lambda m: nav.__setitem__("status", json.loads(m.data)), 10)
s5 = p.create_subscription(AckermannDriveStamped, "/drive_auto", lambda m: nav["auto"].append(m.drive.speed), 10)
s6 = p.create_subscription(String, "/planner/state", lambda m: nav["pstate"].append(json.loads(m.data)), 10)
p.spin_for(3.0)
report(nav["grids"] >= 3 * 4, f"costmap updates: {nav['grids'] / 3:.0f}/s (want >= 4)")
g = nav["grid"]
if g is not None:
    a = np.frombuffer(bytes(g.data), np.int8)
    report(g.header.frame_id == "odom" and g.info.width == g.info.height > 0,
           f"costmap {g.info.width}x{g.info.height} cells of {g.info.resolution} m in {g.header.frame_id}: {int((a >= 0).sum())} seen, {int((a == 100).sum())} wall/obstacle")
report(nav["status"] is not None, f"costmap status: {nav['status']}")
report(not nav["auto"], f"planner off by default: {len(nav['auto'])} autopilot commands (want 0)")

print("== lap recorder + PC stream")
from sensor_msgs.msg import CompressedImage
lapst, pcs = {}, {"rgb": 0, "depth": 0, "bytes": 0}
def on_pc(kind, m):
    pcs[kind] += 1
    pcs["bytes"] += len(m.data)
s7 = p.create_subscription(String, "/laps/status", lambda m: lapst.update(json.loads(m.data)), 10)
s8 = p.create_subscription(CompressedImage, "/pc/rgb/compressed", lambda m: on_pc("rgb", m), qos_profile_sensor_data)
s9 = p.create_subscription(CompressedImage, "/pc/depth/compressedDepth", lambda m: on_pc("depth", m), qos_profile_sensor_data)
p.spin_for(4.0)
report(bool(lapst), f"lap recorder: {lapst} (keyframes only while the car moves)")
if "pc_stream" in names:
    report(pcs["rgb"] >= 4 * 6 and pcs["depth"] >= 4 * 6,
           f"stream to the PC: {pcs['rgb'] / 4:.1f} color + {pcs['depth'] / 4:.1f} depth frames/s, {pcs['bytes'] / 4 / 1e6:.2f} MB/s")
else:
    print("SKIP  stream to the PC: not started (car pc:=true)")

print("== frames")
owners = p.tf_parents.get("base_link", set())
report(owners == {"odom"}, f"base_link's parent on /tf: {owners or 'none'} (want only odom)")
pubs = [i.node_name for i in p.get_publishers_info_by_topic("/tf")]
report("vesc_to_odom_node" not in pubs and "ekf_filter_node" in pubs, f"/tf publishers: {sorted(set(pubs))} (EKF yes, vesc_to_odom no)")

print("== idle")
p.servo.clear(); p.erpm.clear(); p.spin_for(1.0)
cmd = p.msgs["/ackermann_cmd"][-1][1].drive
report(cmd.speed == 0.0, f"nobody driving: gate sends speed {cmd.speed}")
report(bool(p.erpm) and all(e == 0.0 for _, e in p.erpm[-10:]), "VESC gets motor speed 0")

print("== command path: autopilot -> mux -> gate -> VESC")
steer = 0.2
want_servo = a2v["steering_angle_to_servo_gain"] * steer + a2v["steering_angle_to_servo_offset"]
p.servo.clear(); p.send(0.0, steer, 0.6)
got = p.servo[-1][1] if p.servo else None
report(got is not None and abs(got - want_servo) < 1e-3, f"steer {steer} rad -> servo {got} (want {want_servo:.4f})")
p.send(0.0, 0.0, 0.4)
volts = p.msgs["/sensors/core"][-1][1].state.voltage_input
if volts < 6.0:
    p.erpm.clear(); p.send(0.3, 0.0, 0.6)
    lim = p.msgs["/speed_limit"][-1][1].data if p.msgs["/speed_limit"] else 99.0
    sp = min(0.3, lim)
    want = a2v["speed_to_erpm_gain"] * sp
    got = p.erpm[-1][1] if p.erpm else None
    report(got is not None and abs(got - want) < a2v["speed_to_erpm_gain"] * 0.06,
           f"0.3 m/s asked, obstacle limit {lim:.2f} -> motor {got and round(got)} ERPM (want {want:.0f} = {sp:.2f} m/s); "
           f"drive battery off ({volts:.1f} V), car can't move")
    p.estop.publish(Bool(data=True)); p.erpm.clear(); p.send(0.3, 0.0, 0.5)
    report(bool(p.erpm) and p.erpm[-1][1] == 0.0, "e-stop -> motor 0 ERPM")
    p.estop.publish(Bool(data=False)); p.spin_for(0.2)
    # planner switched on with the drive battery off: commands must flow planner -> mux -> gate, capped by the limit
    en = p.create_publisher(Bool, "/autonomy/enable", 10)
    nav["auto"].clear(); p.msgs["/ackermann_cmd"].clear()
    p.spin_for(3.0, lambda: en.publish(Bool(data=True)))
    lim = p.msgs["/speed_limit"][-1][1].data if p.msgs["/speed_limit"] else 99.0
    gate = [m.drive.speed for _, m in p.msgs["/ackermann_cmd"][-20:]]
    last = nav["pstate"][-1] if nav["pstate"] else {}
    report(len(nav["auto"]) >= 3 * 10 and all(v <= max(0.0, lim) + 0.05 for v in gate),
           f"planner on: {len(nav['auto']) / 3:.0f} commands/s, its state {last}; gate passes {max(gate) if gate else None} m/s "
           f"(obstacle limit {lim:.2f})")
    for _ in range(3):
        en.publish(Bool(data=False)); p.spin_for(0.1)
    nav["auto"].clear(); p.spin_for(1.0)
    report(len(nav["auto"]) == 0, f"planner off again: {len(nav['auto'])} commands in 1 s")
else:
    print(f"SKIP  speed command: drive battery is ON ({volts:.1f} V); test speed on a stand by hand")
p.spin_for(0.5)
report(p.msgs["/ackermann_cmd"][-1][1].drive.speed == 0.0, "commands stopped -> back to speed 0")

print("== pose while still")
e = p.msgs["/odometry/filtered"][-1][1]
pos = e.pose.pose.position
report(math.hypot(pos.x, pos.y) < 0.05, f"EKF position ({pos.x:+.3f}, {pos.y:+.3f}) m (car hasn't moved)")

print(f"\n{sum(results)}/{len(results)} passed")
p.destroy_node()
rclpy.try_shutdown()
sys.exit(0 if all(results) else 1)
