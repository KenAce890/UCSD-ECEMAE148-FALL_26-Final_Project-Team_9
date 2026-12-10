"""
Simulated laps through the real lap recorder and PC stream (feature 8). Own ROS domain, no hardware.
    ./robocar26.sh python3 /ws/tests/mapping_sim_check.py

The car drives 2 laps (+ a bit) of the simulated track at 0.8 m/s with a perfect pose (map = odom = truth).
Checks: both laps detected with the right length; keyframes saved; each lap's transforms.json is a valid
nerfstudio set whose poses + intrinsics put the depth back where the world is (floor at z = 0, white pixels on the
track's lines); the start point cloud is there; the PC stream's JPEG and PNG depth decode, depth losslessly.
"""
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ROS_DOMAIN_ID"] = "81"
import cv2  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, CompressedImage, Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

import simworld as sw  # noqa: E402

OUT = "/tmp/map_sim"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
LOG = open(f"{OUT}/nodes.log", "w")
procs = [subprocess.Popen(["ros2", "run", "robocar26_mapping", exe, "--ros-args", *args], start_new_session=True,
                          stdout=LOG, stderr=subprocess.STDOUT)
         for exe, args in (("lap_recorder", ["-p", f"output_dir:={OUT}"]), ("pc_stream", ["-p", "rate:=5.0"]))]

V, LAPS = 0.8, 2.15
CAM = sw.Camera()
TR = sw.Track(a=1.5, r=1.2, half_width=0.45)
world = sw.World(track=TR)
END = LAPS * TR.length / V
rec = {"events": [], "rgb": [], "depth": [], "sent": {}}
stop = threading.Event()

rclpy.init()
n = rclpy.create_node("map_sim")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
ident = TransformStamped()
ident.header.frame_id, ident.child_frame_id = "map", "odom"
ident.transform.rotation.w = 1.0
n.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=sw.static_tfs(CAM) + [ident]))
pub_tf = n.create_publisher(TFMessage, "/tf", 50)
pub_rgb = n.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
pub_info = n.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_depth = n.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
n.create_subscription(String, "laps/event", lambda m: rec["events"].append(json.loads(m.data)), 10)
n.create_subscription(CompressedImage, "pc/rgb/compressed", lambda m: rec["rgb"].append(m), qos_profile_sensor_data)
n.create_subscription(CompressedImage, "pc/depth/compressedDepth", lambda m: rec["depth"].append(m), qos_profile_sensor_data)
ex = MultiThreadedExecutor(3)
ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()


def pose(t):
    return TR.pose(V * min(max(0.0, t), END))


def loop():
    t0 = time.monotonic()
    while not stop.is_set():
        t = time.monotonic() - t0
        x, y, yaw = pose(t)
        st = n.get_clock().now().to_msg()
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = st, "odom", "base_link"
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        pub_tf.publish(TFMessage(transforms=[tf]))
        bgr, dep, _, _ = world.render(x, y, yaw, CAM)
        info = CameraInfo(width=CAM.w, height=CAM.h, k=[CAM.fx, 0.0, CAM.cx, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 1.0],
                          d=[0.0] * 5, distortion_model="plumb_bob")
        info.header.stamp, info.header.frame_id = st, "oak_rgb_camera_optical_frame"
        img = Image(height=CAM.h, width=CAM.w, encoding="bgr8", step=CAM.w * 3, data=bgr.tobytes())
        img.header = info.header
        dimg = Image(height=CAM.h, width=CAM.w, encoding="16UC1", step=CAM.w * 2, data=dep.tobytes())
        dimg.header = info.header
        rec["sent"][(st.sec, st.nanosec)] = dep
        if len(rec["sent"]) > 60:
            rec["sent"].pop(next(iter(rec["sent"])))
        pub_info.publish(info)
        pub_rgb.publish(img)
        pub_depth.publish(dimg)
        time.sleep(0.01)


results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


th = threading.Thread(target=loop, daemon=True)
try:
    time.sleep(4.0)
    th.start()
    time.sleep(END + 4.0)
    stop.set()
    ev = rec["events"]
    check("laps detected", len(ev) == 2, f"{len(ev)} laps: " + ", ".join(f"{e['meters']} m / {e['seconds']} s" for e in ev)
          + f" (track {TR.length:.2f} m)")
    check("lap length right", ev and all(abs(e["meters"] - TR.length) < 0.1 * TR.length for e in ev), "within 10%")
    run = sorted(os.listdir(OUT))
    run = [r for r in run if os.path.isdir(f"{OUT}/{r}")]
    d = f"{OUT}/{run[0]}" if run else ""
    tj = f"{d}/lap_2/transforms.json"
    ok = os.path.exists(tj)
    check("lap_2/transforms.json written", ok, tj)
    if ok:
        meta = json.load(open(tj))
        fr = meta["frames"]
        exp = 2 * TR.length / 0.15
        check("keyframes", 0.5 * exp < len(fr) < 1.5 * exp, f"{len(fr)} keyframes for 2 laps (~{exp:.0f} at one per 15 cm)")
        files_ok = all(os.path.exists(os.path.normpath(f"{d}/lap_2/{f['file_path']}")) and
                       os.path.exists(os.path.normpath(f"{d}/lap_2/{f['depth_file_path']}")) for f in fr)
        check("images + depth files present", files_ok, f"camera {meta['camera_model']} {meta['w']}x{meta['h']}, fx {meta['fl_x']:.1f}")
        K = np.array([[meta["fl_x"], 0, meta["cx"]], [0, meta["fl_y"], meta["cy"]], [0, 0, 1.0]])
        zs, line_err = [], []
        for f in fr[::max(1, len(fr) // 12)]:
            T = np.array(f["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])     # back to OpenCV axes
            bgr = cv2.imread(os.path.normpath(f"{d}/lap_2/{f['file_path']}"))
            dep = cv2.imread(os.path.normpath(f"{d}/lap_2/{f['depth_file_path']}"), cv2.IMREAD_UNCHANGED)
            vs, us = np.nonzero((dep > 0) & (dep < 2500))
            z = dep[vs, us] / 1000.0
            cam = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
            w = cam @ T[:3, :3].T + T[:3, 3]
            floor = w[:, 2] < 0.1
            zs.append(np.abs(w[floor, 2]))
            white = (bgr[vs, us].min(1) > 220) & floor
            line_err.append(np.abs(TR.dist_center(w[white, 0], w[white, 1]) - TR.half_width))
        zs, line_err = np.concatenate(zs), np.concatenate(line_err)
        check("poses + intrinsics: floor back at z = 0", np.percentile(zs, 95) < 0.02, f"95% within {np.percentile(zs, 95) * 100:.1f} cm")
        check("poses + intrinsics: white pixels on the track lines", line_err.size and np.percentile(line_err, 95) < 0.04,
              f"95% within {np.percentile(line_err, 95) * 100:.1f} cm of a line ({line_err.size} px)")
        ply = f"{d}/lap_2/sparse_pc.ply"
        npts = int(open(ply, "rb").read(200).split(b"element vertex ")[1].split(b"\n")[0]) if os.path.exists(ply) else 0
        check("start point cloud", npts > 10000, f"{npts} points in {ply}")
    check("PC stream sends", len(rec["rgb"]) > 3 * END * 0.5 and len(rec["depth"]) > 3 * END * 0.5,
          f"{len(rec['rgb'])} color, {len(rec['depth'])} depth in {END:.0f} s (rate 5/s)")
    if rec["rgb"] and rec["depth"]:
        c = cv2.imdecode(np.frombuffer(bytes(rec["rgb"][-1].data), np.uint8), cv2.IMREAD_COLOR)
        same = 0
        for m in rec["depth"][-10:]:
            dd = cv2.imdecode(np.frombuffer(bytes(m.data)[12:], np.uint8), cv2.IMREAD_UNCHANGED)
            orig = rec["sent"].get((m.header.stamp.sec, m.header.stamp.nanosec))
            same += orig is not None and dd is not None and np.array_equal(dd, orig)
        check("PC stream decodes (JPEG color, lossless depth)", c is not None and c.shape == (CAM.h, CAM.w, 3) and same > 0,
              f"color {c.shape if c is not None else None}, depth identical to what was sent in {same} of last 10 checked")
finally:
    stop.set()
    for p in procs:
        os.killpg(p.pid, signal.SIGINT)
    time.sleep(2)
    ex.shutdown()
    n.destroy_node()
    rclpy.try_shutdown()
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
