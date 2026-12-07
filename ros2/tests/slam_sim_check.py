"""
Simulated laps through the real localization stack (ekf_inputs + EKF + RTAB-Map visual odometry + SLAM, as
localization.launch.py starts them), no hardware. Own ROS domain, runs next to the live car stack.
    ./robocar26.sh python3 /ws/tests/slam_sim_check.py

The sim (simworld.py) renders the camera (320x200 color + aligned depth) in a textured room with a track, and
fakes the other sensors worse than the real ones: wheel speed 6% too high, turn rate from steering 15% wrong,
gyro bias + noise. The car stands 4 s (gyro calibration), then drives 2 laps of the track at 0.6 m/s.
Checks: visual odometry runs and measures the right speed; the EKF uses it; RTAB-Map closes the loop on lap 2;
the map pose (map -> base_link) stays close to the truth; the TF tree map -> odom -> base_link -> camera is whole.
"""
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
os.environ["ROS_DOMAIN_ID"] = "79"
import cv2  # noqa: E402
import rclpy  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from rtabmap_msgs.msg import Info  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from tf2_ros import Buffer, TransformListener  # noqa: E402

import simworld as sw  # noqa: E402

DB = "/tmp/slam_sim/rtabmap.db"
shutil.rmtree(os.path.dirname(DB), ignore_errors=True)
os.makedirs(os.path.dirname(DB))
LOG = open("/tmp/slam_sim/launch.log", "w")       # the stack's output, to look at when something fails
VO = os.environ.get("VO", "cuvslam")              # VO=rtabmap: RTAB-Map visual odometry on the CPU
proc = subprocess.Popen(["ros2", "launch", "robocar26_localization", "localization.launch.py", "camera:=false", "map:=new",
                         f"database:={DB}", f"vo:={VO}"], start_new_session=True, stdout=LOG, stderr=subprocess.STDOUT)

V, LAPS, STILL = 0.6, 2, 4.0
CAM = sw.Camera()
COURSE = os.environ.get("COURSE", "stadium")      # COURSE=courtyard: the real courtyard track
if COURSE == "courtyard":
    _tr, _scen, _fb, _tb = sw.courtyard()
    world = sw.World(room=40.0, track=_tr, walls_on=False, floor_bgr=_fb, track_bgr=_tb)
    world.boxes += _scen
    # the courtyard renders at ~2-3 fps on the Nano next to the SLAM stack: at 0.6 m/s that's 25 cm between frames
    # (the real camera at 30 fps: 2 cm), more than visual odometry can track. Drive slower so frames are ~10 cm apart.
    V = float(os.environ.get("SIM_SPEED", 0.25))
else:
    world = sw.World(track=sw.Track(a=1.5, r=1.2, half_width=0.45))
    world.boxes += [sw.Box((0.6, 0.1, 0), (0.9, 0.4, 0.4), "wall", 21), sw.Box((-2.6, 2.2, 0), (-2.2, 2.6, 0.7), "wall", 22),
                    sw.Box((2.7, -0.3, 0), (3.0, 0.3, 0.5), "wall", 23)]
TR = world.track
DRIVE = LAPS * TR.length / V
X0, Y0, YAW0 = TR.pose(0.0)
rng = np.random.default_rng(3)


def truth(t):
    """(x, y, yaw, v, yaw_rate) relative to the start pose."""
    td = min(max(0.0, t - STILL), DRIVE)
    moving = STILL < t < STILL + DRIVE
    x, y, yaw = TR.pose(V * td)
    v = V if moving else 0.0
    # odom starts at the car's start pose, facing +x: rotate world offsets by -YAW0 (the courtyard starts at 178°)
    dx, dy = x - X0, y - Y0
    c0, s0 = math.cos(YAW0), math.sin(YAW0)
    return c0 * dx + s0 * dy, -s0 * dx + c0 * dy, yaw - YAW0, v, v * TR.curvature(V * td), (x, y, yaw)


rclpy.init()
n = rclpy.create_node("slam_sim")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=sw.static_tfs(CAM)))
pub_rgb = n.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
pub_mono = n.create_publisher(Image, "oak/rgb/image_mono", qos_profile_sensor_data)   # as oak_node (cuVSLAM)
pub_info = n.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_depth = n.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
pub_imu = n.create_publisher(Imu, "oak/imu/data", qos_profile_sensor_data)
pub_odom = n.create_publisher(Odometry, "odom", 10)
tf = Buffer()
TransformListener(tf, n)
rec = {"frames": 0, "vo": [], "vo_pose": [], "vo_ekf": [], "vo_lost": 0, "vo_clean": 0, "ekf": [], "map": [], "loops": set(), "grid": None}


def on_vo(m):
    if m.pose.covariance[0] >= 999:
        rec["vo_lost"] += 1
    else:
        rec["vo"].append((time.monotonic() - T0, m.twist.twist.linear.x))
        p = m.pose.pose.position
        rec["vo_pose"].append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, time.monotonic() - T0, p.x, p.y))


n.create_subscription(Odometry, "slam/odom", on_vo, 10)
def on_vo_clean(m):
    rec["vo_clean"] += 1
    rec["vo_ekf"].append((time.monotonic() - T0, m.twist.twist.linear.x))


n.create_subscription(Odometry, "vo/odom", on_vo_clean, 10)
n.create_subscription(Odometry, "odometry/filtered", lambda m: rec["ekf"].append(
    (time.monotonic() - T0, m.pose.pose.position.x, m.pose.pose.position.y)), 10)
n.create_subscription(Info, "slam/info", lambda m: m.loop_closure_id > 0 and rec["loops"].add(m.loop_closure_id), 10)
n.create_subscription(OccupancyGrid, "slam/map", lambda m: rec.__setitem__("grid", m), latched)
ex = MultiThreadedExecutor(3)
ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()
time.sleep(6.0)                                   # let the stack start
T0 = time.monotonic()
END = STILL + DRIVE + 3.0
stop = threading.Event()


def stamp_now():
    return n.get_clock().now().to_msg()


def sensors():
    k = 0
    while not stop.is_set():
        t = time.monotonic() - T0
        *_, v, w, _ = truth(t)
        st = stamp_now()
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = st, "oak_imu_frame"
        imu.angular_velocity.z = w + 0.004 + 0.003 * rng.standard_normal()
        imu.angular_velocity.x, imu.angular_velocity.y = 0.002 + 0.003 * rng.standard_normal(), 0.003 * rng.standard_normal()
        imu.linear_acceleration.x = 0.05 * rng.standard_normal()
        imu.linear_acceleration.y = v * w + 0.05 * rng.standard_normal()
        imu.linear_acceleration.z = 9.81 + 0.05 * rng.standard_normal()
        pub_imu.publish(imu)
        if k % 2 == 0:
            o = Odometry()
            o.header.stamp, o.header.frame_id, o.child_frame_id = st, "odom", "base_link"
            o.twist.twist.linear.x = v * 1.06 * (1 + 0.02 * rng.standard_normal()) if v else 0.0
            o.twist.twist.angular.z = w * 1.15
            pub_odom.publish(o)
        k += 1
        time.sleep(max(0.0, T0 + k * 0.01 - time.monotonic()))


def camera():
    k = 0
    while not stop.is_set():
        t = time.monotonic() - T0
        *_, (x, y, yaw) = truth(t)
        st = stamp_now()
        bgr, dep, _, _ = world.render(x, y, yaw, CAM, noise=0.004, rng=rng)
        info = CameraInfo(width=CAM.w, height=CAM.h, k=[CAM.fx, 0.0, CAM.cx, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 1.0],
                          p=[CAM.fx, 0.0, CAM.cx, 0.0, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 0.0, 1.0, 0.0],
                          r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], distortion_model="plumb_bob", d=[0.0] * 5)
        info.header.stamp, info.header.frame_id = st, "oak_rgb_camera_optical_frame"
        img = Image(height=CAM.h, width=CAM.w, encoding="bgr8", step=CAM.w * 3, data=bgr.tobytes())
        img.header = info.header
        dimg = Image(height=CAM.h, width=CAM.w, encoding="16UC1", step=CAM.w * 2, data=dep.tobytes())
        dimg.header = info.header
        pub_info.publish(info)
        pub_rgb.publish(img)
        if VO == "cuvslam":
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mono = Image(height=CAM.h, width=CAM.w, encoding="mono8", step=CAM.w, data=g.tobytes())
            mono.header = info.header
            pub_mono.publish(mono)
        pub_depth.publish(dimg)
        rec["frames"] += 1
        try:
            tr = tf.lookup_transform("map", "base_link", rclpy.time.Time()).transform
            tx, ty, *_ = truth(time.monotonic() - T0)
            rec["map"].append((t, tr.translation.x, tr.translation.y, tx, ty))
        except Exception:  # noqa: BLE001
            pass
        k += 1
        time.sleep(max(0.0, T0 + k / 15.0 - time.monotonic()))


results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


th = [threading.Thread(target=f, daemon=True) for f in (sensors, camera)]
try:
    for x in th:
        x.start()
    print(f"driving {LAPS} laps of {TR.length:.1f} m at {V} m/s ({END:.0f} s)...", flush=True)
    time.sleep(END)
    stop.set()
    time.sleep(0.5)
    moving = [(t, v) for t, v in rec["vo"] if STILL + 1 < t < STILL + DRIVE - 0.5]
    n_vo = len(rec["vo"]) + rec["vo_lost"]
    check("visual odometry keeps up with the camera", n_vo >= 0.9 * rec["frames"],
          f"{n_vo} results for {rec['frames']} frames ({rec['frames'] / END:.1f} fps: the sim's rendering speed)")
    lost_frac = rec["vo_lost"] / max(1, len(rec["vo"]) + rec["vo_lost"])
    check("visual odometry rarely lost", lost_frac < 0.1, f"{100 * lost_frac:.1f}% lost")
    med = float(np.median([v for _, v in moving])) if moving else 0.0
    me = [v for t, v in rec["vo_ekf"] if STILL + 1 < t < STILL + DRIVE - 0.5]
    mede = float(np.median(me)) if me else 0.0
    check("visual odometry speed the EKF gets", abs(mede - V) < 0.05 * V,
          f"median {mede:.3f} m/s (true {V}, wheels say {V * 1.06:.3f}; its own twist said {med:.3f})")
    vp = np.array([r for r in rec["vo_pose"] if STILL + 1 < r[1] < STILL + DRIVE - 0.5])
    if len(vp) > 10:                               # speed from its poses over ~1 s, by message stamps
        k = max(1, int(len(vp) / (vp[-1, 1] - vp[0, 1])))
        sp = np.hypot(vp[k:, 2] - vp[:-k, 2], vp[k:, 3] - vp[:-k, 3]) / np.maximum(1e-3, vp[k:, 0] - vp[:-k, 0])
        print(f"      (speed from its poses: median {np.median(sp):.3f} m/s; from its twist {med:.3f})", flush=True)
    check("EKF gets the cleaned visual odometry", rec["vo_clean"] > 0.45 * len(rec["vo"]), f"/vo/odom {rec['vo_clean']} msgs")

    ekf = np.array([(t, x, y) for t, x, y in rec["ekf"] if t > 0])
    tr = np.array([truth(t)[:2] for t in ekf[:, 0]])
    e_ekf = np.hypot(ekf[:, 1] - tr[:, 0], ekf[:, 2] - tr[:, 1])
    # limits were set on the 13.5 m stadium lap; drift grows with distance, so scale them by lap length
    LS = max(1.0, TR.length / 13.5)
    check("EKF (wheels + gyro + visual odometry) drift", e_ekf.max() < 0.5 * LS,
          f"max {e_ekf.max():.2f} m (limit {0.5 * LS:.2f}), end {e_ekf[-1]:.2f} m over {LAPS * TR.length:.0f} m "
          f"(wheels alone are 6% long)")
    check("loop closure on lap 2", len(rec["loops"]) >= 1, f"{len(rec['loops'])} loop closures")
    m = np.array(rec["map"])
    check("map pose follows the car", len(m) > 100, f"{len(m)} poses map -> base_link")
    if len(m):
        e_map = np.hypot(m[:, 1] - m[:, 3], m[:, 2] - m[:, 4])
        lap2 = m[:, 0] > STILL + DRIVE / 2
        check("map pose error (lap 2 and end)", e_map[lap2].max() < 0.35 * LS and e_map[-1] < 0.2,
              f"max lap 2 {e_map[lap2].max():.2f} m, end {e_map[-1]:.2f} m (EKF alone end {e_ekf[-1]:.2f} m)")
    g = rec["grid"]
    occ = int((np.array(g.data) > 50).sum()) if g else 0
    check("2D map grid", g is not None and occ > 100, f"{g and g.info.width}x{g and g.info.height} cells, {occ} occupied")
    chain = []
    for a, b in (("map", "odom"), ("odom", "base_link"), ("base_link", "oak_rgb_camera_optical_frame")):
        try:
            tf.lookup_transform(a, b, rclpy.time.Time())
            chain.append(True)
        except Exception:  # noqa: BLE001
            chain.append(False)
    check("TF tree map -> odom -> base_link -> camera", all(chain), str(chain))
finally:
    stop.set()
    os.killpg(proc.pid, signal.SIGINT)
    time.sleep(3)
    ex.shutdown()
    n.destroy_node()
    rclpy.try_shutdown()
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
