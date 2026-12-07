"""
VIGS-Fusion (live Gaussian splats on the GPU) on simulated laps, no hardware. Own ROS domain.
Runs in the VIGS container:  ./robocar26.sh vigs-test      (CAP=60000 ... to test the Gaussian cap)

Same sim as slam_sim_check.py (320x200 color + depth in mm, IMU with gravity, camera_info, TF). The car stands
4 s (IMU init), then drives 2 laps; a /laps/event is sent after lap 1, /vigs/save at the end.
Checks: VIGS starts tracking and keeps processing frames; Gaussians grow but never pass the cap; no tile entries
dropped; lap_1.ply + latest.ply saved, complete, with <= cap vertices; its pose follows the true path (after
aligning start frames); and how much memory it really takes (host MemAvailable drop: CUDA memory on the Jetson
is shared, so this counts GPU buffers too).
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
os.environ["ROS_DOMAIN_ID"] = "82"
import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu  # noqa: E402
from std_msgs.msg import Empty, String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

import simworld as sw  # noqa: E402

CAP = int(os.environ.get("CAP", "1500000"))
OUT = os.environ.get("VIGS_OUT", "/tmp/vigs_sim")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)


def mem_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024
    return 0.0


MEM0 = mem_available_mb()
LOG = open(f"{OUT}/launch.log", "w")
LAUNCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docker", "vigs", "vigs_car.launch.py")
proc = subprocess.Popen(["ros2", "launch", LAUNCH, f"max_gaussians:={CAP}", f"save_dir:={OUT}/splats"],
                        start_new_session=True, stdout=LOG, stderr=subprocess.STDOUT)

V, LAPS, STILL = 0.5, 2, 4.0
CAM = sw.Camera()
COURSE = os.environ.get("COURSE", "stadium")      # COURSE=courtyard: the real courtyard track (41.5 m a lap)
if COURSE == "courtyard":
    _tr, _scen, _fb, _tb = sw.courtyard()
    world = sw.World(room=40.0, track=_tr, walls_on=False, floor_bgr=_fb, track_bgr=_tb)
    world.boxes += _scen
    _px, _py, _ = _tr.pose(15.0, -1.05)            # beside the long straight (right of the lane)
    _ox, _oy, _ = _tr.pose(38.0, 1.05)             # beside the other straight (left of the lane)
    PERSON = sw.Box((_px - 0.15, _py - 0.15, 0), (_px + 0.15, _py + 0.15, 1.0), "person", 31)
    OBST = sw.Box((_ox - 0.15, _oy - 0.15, 0), (_ox + 0.15, _oy + 0.15, 0.3), "obstacle", 32)
    world.boxes += [PERSON, OBST]
else:
    # room 12 m: its walls are 3.3-4.8 m from the track, outside the 3 m track area VIGS keeps (must be trimmed)
    world = sw.World(room=12.0, track=sw.Track(a=1.5, r=1.2, half_width=0.45))
    PERSON = sw.Box((-0.15, -1.95, 0), (0.15, -1.65, 1.0), "person", 31)      # beside the track, standing still
    OBST = sw.Box((-0.15, 1.6, 0), (0.15, 1.9, 0.3), "obstacle", 32)          # beside the track
    world.boxes += [sw.Box((0.6, 0.1, 0), (0.9, 0.4, 0.4), "wall", 21), sw.Box((-2.6, 2.2, 0), (-2.2, 2.6, 0.7), "wall", 22),
                    sw.Box((2.7, -0.3, 0), (3.0, 0.3, 0.5), "wall", 23), PERSON, OBST]
TR = world.track
LAP_T = TR.length / V
ACC = 1.0                                          # m/s²: the car speeds up / slows down (the IMU must feel it)
T_ACC = V / ACC
DIST = LAPS * TR.length
DRIVE = LAPS * LAP_T + T_ACC                       # start + cruise + stop
rng = np.random.default_rng(5)


def profile(t):
    """distance, speed, forward acceleration at time t: still, speed up at ACC, cruise at V, slow down, still.
    (It used to jump 0 -> V with no acceleration on the IMU: camera and IMU disagreed, VIGS's pose ran off.)"""
    td = t - STILL
    if td <= 0:
        return 0.0, 0.0, 0.0
    if td < T_ACC:
        return 0.5 * ACC * td * td, ACC * td, ACC
    if td < DRIVE - T_ACC:
        return V * T_ACC / 2 + V * (td - T_ACC), V, 0.0
    if td < DRIVE:
        r = DRIVE - td
        return DIST - 0.5 * ACC * r * r, ACC * r, -ACC
    return DIST, 0.0, 0.0


def truth(t):
    s, v, _ = profile(t)
    x, y, yaw = TR.pose(s)
    return x, y, yaw, v, v * TR.curvature(s)


rclpy.init()
n = rclpy.create_node("vigs_sim")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=sw.static_tfs(CAM)))
pub_rgb = n.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
pub_info = n.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_depth = n.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
pub_imu = n.create_publisher(Imu, "oak/imu/data", qos_profile_sensor_data)
pub_cls = n.create_publisher(Image, "oak/nn/classes", qos_profile_sensor_data)   # as oak_node: 1 track 2 obstacle 3 person
pub_lap = n.create_publisher(String, "laps/event", 10)
pub_save = n.create_publisher(Empty, "vigs/save", 10)
rec = {"frames": 0, "status": [], "odom": [], "mem_min": MEM0}
T0 = time.monotonic()        # reset when driving starts; must exist before the first callback (VIGS publishes
                             # status from startup: a NameError here killed the executor thread -> 0 messages)


def on_odom(m):
    p = m.pose.pose.position
    rec["odom"].append((time.monotonic() - T0, p.x, p.y, p.z))


n.create_subscription(String, "vigs/status", lambda m: rec["status"].append((time.monotonic() - T0, json.loads(m.data))), 10)
n.create_subscription(Odometry, "vigs/odom", on_odom, 50)
ex = MultiThreadedExecutor(3)
ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()
time.sleep(8.0)                                   # VIGS reserves its GPU buffers at start
MEM_START = mem_available_mb()
T0 = time.monotonic()
END = STILL + DRIVE + 4.0
stop = threading.Event()


def sensors():
    """IMU at 200 Hz in oak_imu_frame (= camera body: x forward, y left, z up), gravity included."""
    k = 0
    while not stop.is_set():
        t = time.monotonic() - T0
        *_, v, w = truth(t)
        a_fwd = profile(t)[2]
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = n.get_clock().now().to_msg(), "oak_imu_frame"
        imu.angular_velocity.z = w + 0.003 + 0.003 * rng.standard_normal()
        imu.angular_velocity.x, imu.angular_velocity.y = 0.003 * rng.standard_normal(), 0.003 * rng.standard_normal()
        imu.linear_acceleration.x = a_fwd + 0.05 * rng.standard_normal()
        imu.linear_acceleration.y = v * w + 0.05 * rng.standard_normal()
        imu.linear_acceleration.z = 9.81 + 0.05 * rng.standard_normal()
        pub_imu.publish(imu)
        k += 1
        time.sleep(max(0.0, T0 + k * 0.005 - time.monotonic()))


def camera():
    k = 0
    while not stop.is_set():
        t = time.monotonic() - T0
        x, y, yaw, *_ = truth(t)
        bgr, dep, cls, _ = world.render(x, y, yaw, CAM, noise=0.004, rng=rng)
        info = CameraInfo(width=CAM.w, height=CAM.h, k=[CAM.fx, 0.0, CAM.cx, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 1.0],
                          p=[CAM.fx, 0.0, CAM.cx, 0.0, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 0.0, 1.0, 0.0],
                          r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], distortion_model="plumb_bob", d=[0.0] * 5)
        info.header.stamp, info.header.frame_id = n.get_clock().now().to_msg(), "oak_rgb_camera_optical_frame"
        img = Image(height=CAM.h, width=CAM.w, encoding="bgr8", step=CAM.w * 3, data=bgr.tobytes())
        img.header = info.header
        dimg = Image(height=CAM.h, width=CAM.w, encoding="16UC1", step=CAM.w * 2, data=dep.tobytes())
        dimg.header = info.header
        pub_info.publish(info)
        pub_rgb.publish(img)
        pub_depth.publish(dimg)
        cimg = Image(height=CAM.h, width=CAM.w, encoding="mono8", step=CAM.w, data=cls.astype(np.uint8).tobytes())
        cimg.header = info.header
        pub_cls.publish(cimg)
        rec["frames"] += 1
        rec["mem_min"] = min(rec["mem_min"], mem_available_mb())
        k += 1
        time.sleep(max(0.0, T0 + k / 10.0 - time.monotonic()))


results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def ply_vertices(path):
    """vertex count from the header, and whether the file is as long as the header says (binary PLY)."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n") and len(head) < 20000:
            head += f.read(1)
    lines = head.decode(errors="replace").splitlines()
    nv = next((int(x.split()[-1]) for x in lines if x.startswith("element vertex")), -1)
    sizes = {"float": 4, "double": 8, "uchar": 1, "char": 1, "int": 4, "uint": 4, "short": 2, "ushort": 2}
    per = sum(sizes.get(x.split()[1], 4) for x in lines if x.startswith("property"))
    binary = any("binary" in x for x in lines)
    complete = (os.path.getsize(path) == len(head) + nv * per) if binary else os.path.getsize(path) > len(head)
    return nv, complete


def align(a, b):
    """best rotation + translation taking points a onto b (Umeyama, no scale): b ~ a @ R.T + t."""
    ma, mb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - mb).T @ (a - ma))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0] * (a.shape[1] - 1) + [d]) @ vt
    return r, mb - ma @ r.T


def ply_xyz(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.read(1)
        lines = head.decode().splitlines()
        nv = next(int(x.split()[-1]) for x in lines if x.startswith("element vertex"))
        nprop = sum(1 for x in lines if x.startswith("property"))
        return np.frombuffer(f.read(nv * nprop * 4), np.float32).reshape(nv, nprop)[:, :3].astype(float)


def in_box(p, b, m):
    return ((p[:, 0] > b.lo[0] - m) & (p[:, 0] < b.hi[0] + m) & (p[:, 1] > b.lo[1] - m) & (p[:, 1] < b.hi[1] + m)
            & (p[:, 2] > b.lo[2] - m) & (p[:, 2] < b.hi[2] + m))


th = [threading.Thread(target=f, daemon=True) for f in (sensors, camera)]
try:
    for x in th:
        x.start()
    print(f"VIGS-Fusion, cap {CAP:,} Gaussians: {LAPS} laps of {TR.length:.1f} m at {V} m/s ({END:.0f} s)...", flush=True)
    time.sleep(STILL + LAP_T)
    pub_lap.publish(String(data=json.dumps({"lap": 1})))
    time.sleep(LAP_T + 2.0)
    pub_save.publish(Empty())
    time.sleep(END - (STILL + DRIVE + 2.0))
    stop.set()
    time.sleep(1.0)

    st = rec["status"]
    last = st[-1][1] if st else {}
    check("VIGS-Fusion runs and publishes status", len(st) > 10, f"{len(st)} status msgs, last {last}")
    fr = last.get("frames", 0)
    check("processes camera frames", fr > 0.3 * rec["frames"],
          f"{fr} of {rec['frames']} frames sent ({fr / max(1.0, END):.1f}/s; fine if it lags: it's lap by lap)")
    g = [s.get("gaussians", 0) for _, s in st]
    check("builds a map (Gaussians grow)", g and max(g) > 1000, f"max {max(g) if g else 0:,} Gaussians")
    check("never more Gaussians than the cap", g and max(g) <= CAP and last.get("max_gaussians") == CAP,
          f"max {max(g) if g else 0:,} <= cap {CAP:,} (status says cap {last.get('max_gaussians')})")
    check("no tile entries dropped (tile_reserve big enough)", last.get("dropped_tile_entries", -1) == 0,
          f"{last.get('dropped_tile_entries')} dropped")
    for name in ("lap_1.ply", "latest.ply"):
        p = f"{OUT}/splats/{name}"
        if os.path.exists(p):
            nv, ok = ply_vertices(p)
            check(f"saved {name}", ok and 0 < nv <= CAP, f"{nv:,} Gaussians, {os.path.getsize(p) / 1e6:.1f} MB, complete: {ok}")
        else:
            check(f"saved {name}", False, "missing")
    print(f"      status: peak tile entries {last.get('peak_tile_entries', 0):,} of {last.get('tile_entry_capacity', 0):,}"
          f" reserved ({last.get('peak_tile_entries', 0) / max(1, last.get('gaussians', 1)):.1f} per Gaussian);"
          f" trimmed {last.get('roi_removed', 0):,}; frames with masks {last.get('masked_frames', 0)}", flush=True)
    check("person/obstacle masks applied", last.get("masked_frames", 0) > 10, f"{last.get('masked_frames', 0)} frames masked")
    o = np.array([r for r in rec["odom"] if r[0] > STILL])
    R = None
    if len(o) > 20:
        # /vigs/odom is the IMU (= camera body, cam.x ahead of base_link, cam.z up)
        tr3 = np.array([(x + CAM.x * math.cos(yaw), y + CAM.x * math.sin(yaw), CAM.z)
                        for x, y, yaw, *_ in (truth(t) for t in o[:, 0])])
        R, tvec = align(o[:, 1:4], tr3)
        e = np.linalg.norm(o[:, 1:4] @ R.T + tvec - tr3, axis=1)
        check("its pose follows the true path", e.max() < 0.3,
              f"after aligning: mean {e.mean():.3f} m, max {e.max():.3f} m over {LAPS * TR.length:.0f} m ({len(o)} poses)")
    else:
        check("its pose follows the true path", False, f"only {len(o)} poses on /vigs/odom")
    p = f"{OUT}/splats/latest.ply"
    if R is not None and os.path.exists(p):
        pts = ply_xyz(p) @ R.T + tvec                    # splat in the sim's world frame
        pts = pts[np.isfinite(pts).all(1)]
        d_track = TR.dist_center(pts[:, 0], pts[:, 1])
        far = float(np.mean(d_track > 3.3)) if len(pts) else 1.0
        check("trimmed to the track area (3 m)", far < 0.02 and last.get("roi_removed", 0) > 0,
              f"{100 * far:.1f}% of {len(pts):,} Gaussians > 3.3 m from the track (room walls are 3.3-4.8 m out);"
              f" {last.get('roi_removed', 0):,} trimmed")
        n_obst, n_pers = int(in_box(pts, OBST, 0.08).sum()), int(in_box(pts, PERSON, 0.08).sum())
        check("obstacle beside the track is in the splat", n_obst > 30, f"{n_obst} Gaussians on it")
        check("person is not (masked out)", n_pers < 0.3 * max(n_obst, 1),
              f"{n_pers} Gaussians on the person (1 m tall) vs {n_obst} on the 0.3 m obstacle")
    else:
        check("splat geometry checks", False, "no aligned poses or no latest.ply")
    used = MEM0 - rec["mem_min"]
    check("memory within 2.2 GB", used < 2200,
          f"{used:.0f} MB in all (reserved at start {MEM0 - MEM_START:.0f} MB, grew {MEM_START - rec['mem_min']:.0f} MB while mapping);"
          f" {rec['mem_min']:.0f} MB still free")
finally:
    stop.set()
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(20)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, signal.SIGKILL)
    print(f"{sum(results)}/{len(results)} passed  (log: {OUT}/launch.log)")
    rclpy.try_shutdown()
sys.exit(0 if results and all(results) else 1)
