"""
Closed-loop drive in a simulated world through the real nodes: obstacle node -> costmap -> planner ->
ackermann_mux -> drive_gate (obstacle speed limit required, as in car.launch.py). Own ROS domain, no hardware.
    ./robocar26.sh python3 /ws/tests/nav_sim_check.py

The sim (simworld.py) renders the camera (320x200 color + aligned depth) and the model's masks (racetrack,
obstacle) from the car's pose, and moves the car with what the gate sends (kinematic bicycle, speed and steering
lag). Track: 1.2 m wide stadium with white edge lines; an obstacle on the track on the far straight.
  1. autonomy off -> the car doesn't move
  2. autonomy on  -> one full lap: never over a line, around the obstacle without touching it
  3. a barrier across the whole track -> stops at the stop distance, backs up to 1.5 ft, then waits
NIGHT=1: night lighting; COURSE=courtyard: the real courtyard track; YELLOW=1: yellow center dashes + other paint.
OBSTACLES=none|edge|slalom|corner|cones|gap|mixed: other obstacle sets (see OBSTACLE_SETS; default: one box).
"""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["ROS_DOMAIN_ID"] = "80"
NIGHT = os.environ.get("NIGHT") == "1"      # NIGHT=1: lit track at night + a weaker model (see camera())
import cv2  # noqa: E402
import rclpy  # noqa: E402
from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

import simworld as sw  # noqa: E402

pfx = lambda p: subprocess.check_output(["ros2", "pkg", "prefix", p], text=True).strip()
share = lambda p: pfx(p) + f"/share/{p}"
car_yaml = share("robocar26_bringup") + "/config/car.yaml"
geo = yaml.safe_load(open(share("robocar26_bringup") + "/config/robot.yaml"))
WB = yaml.safe_load(open(car_yaml))["vesc_to_odom_node"]["ros__parameters"]["wheelbase"]
BUMPER, HALF_W = geo["car"]["rear_axle_to_front_bumper"], geo["car"]["width"] / 2
REAR = geo["car"]["length"] - BUMPER
os.makedirs("/tmp/nav_sim", exist_ok=True)
LOG = open("/tmp/nav_sim/nodes.log", "w")
one = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run(*args):
    return subprocess.Popen(["ros2", "run", *args], start_new_session=True, stdout=LOG, stderr=subprocess.STDOUT, env=one)


# The courtyard sim renders only ~2 fps on the Nano (212 scenery boxes, next to the whole stack); the real camera
# runs 15+ fps. The car's freshness limits (costmap 0.6 s, obstacle speed limit 0.5 s) are right for 15 fps but
# trip on every 0.5 s frame gap here, so in the courtyard sim only they're set to ~3 sim frames. The car's
# config is unchanged.
SLOW_SIM = os.environ.get("COURSE", "stadium") == "courtyard"
gate_extra = ["-p", "limit_timeout:=1.6"] if SLOW_SIM else []
# Same reason, for stopping: at ~4 fps the car sees an obstacle ~0.5 s late (frame gap + age), 40 cm at 0.8 m/s
# (the real camera: ~0.1 s, 8 cm). Half speed keeps the distance moved per frame near the stadium sim's.
plan_extra = ["-p", "costmap_timeout:=1.6", "-p", "max_speed:=0.4"] if SLOW_SIM else []
procs = [
    run("ackermann_mux", "ackermann_mux", "--ros-args", "--params-file", car_yaml, "-r", "ackermann_cmd:=ackermann_cmd_mux"),
    run("robocar26_bringup", "drive_gate", "--ros-args", "--params-file", car_yaml, "-p", "require_speed_limit:=true", *gate_extra),
    run("robocar26_perception", "obstacle_node", "--ros-args", "--params-file", share("robocar26_perception") + "/config/perception.yaml",
        "-p", "view_port:=0"),
    run("robocar26_navigation", "costmap_node", "--ros-args", "--params-file", share("robocar26_navigation") + "/config/navigation.yaml",
        "-p", "line_map:=/tmp/nav_sim/lines.npz", "-p", "view_port:=0"),
    run("robocar26_navigation", "planner_node", "--ros-args", "-r", "__node:=planner", "--params-file",
        share("robocar26_navigation") + "/config/navigation.yaml", *plan_extra),
]

CAM = sw.Camera(x=geo["camera"]["x"], z=geo["camera"]["z"], pitch=geo["camera"]["pitch"])
COURSE = os.environ.get("COURSE", "stadium")      # COURSE=courtyard: the real courtyard track (tests/courtyard.npz)
if COURSE == "courtyard":
    TR, SCENERY, FLOOR, TRACKC = sw.courtyard()
    world = sw.World(room=40.0, track=TR, night=dict(sw.NIGHT) if NIGHT else None, walls_on=False,
                     floor_bgr=FLOOR, track_bgr=TRACKC)
    world.boxes += SCENERY
else:
    TR = sw.Track(a=2.0, r=1.3, half_width=0.6)
    world = sw.World(room=9.0, track=TR, night=dict(sw.NIGHT) if NIGHT else None)
if os.environ.get("YELLOW") == "1":               # YELLOW=1: yellow dashed center line + other white paint 0.5 m
    world.center_dashes, world.decoy_line_m = True, 0.5   # outside the track on half the course (must not be a wall)
# model at night, from the car's model on your dark test frames: obstacles found a bit less often; people barely
# in the dark data, so often missed or called an obstacle. Per frame:
MISS = {"obstacle": 0.35, "person": 0.5} if NIGHT else {"obstacle": 0.0, "person": 0.0}
PERSON_AS_OBSTACLE = 0.3 if NIGHT else 0.0
if COURSE == "courtyard":                         # middle of the long straight, 10 cm left of center
    _ox, _oy, _ = TR.pose(15.0, 0.10)
    OBST = sw.Box((_ox - 0.075, _oy - 0.075, 0), (_ox + 0.075, _oy + 0.075, 0.25), "obstacle", 31)
else:
    OBST = sw.Box((-0.075, TR.r + 0.025, 0), (0.075, TR.r + 0.175, 0.25), "obstacle", 31)   # far straight, 10 cm left of center
# OBSTACLES=<set> (courtyard: track 41.5 m, half width 0.7 m, curves at ~5-10 m and ~25-33 m; + = left of center):
#   (s along the track m, lateral m, size m, height m)
OBSTACLE_SETS = {
    "one":    None,                                                        # the default above
    "none":   [],
    "edge":   [(15.0, 0.38, 0.15, 0.25)],                                  # hugging the left line: pass on the right
    "slalom": [(13.0, 0.22, 0.15, 0.25), (16.5, -0.22, 0.15, 0.25), (20.0, 0.22, 0.15, 0.25)],
    "corner": [(8.0, 0.0, 0.15, 0.25), (29.0, 0.20, 0.15, 0.25)],          # in the middle of both curves
    "cones":  [(15.0, 0.0, 0.10, 0.15), (37.5, -0.15, 0.10, 0.15), (2.0, 0.15, 0.10, 0.15)],   # small and low
    "gap":    [(18.0, 0.32, 0.15, 0.25), (18.0, -0.32, 0.15, 0.25)],       # two side by side: 0.49 m gap in the middle
    "mixed":  [(3.0, -0.2, 0.12, 0.2), (8.0, 0.25, 0.15, 0.25), (15.0, 0.0, 0.2, 0.3), (21.0, -0.3, 0.15, 0.25),
               (29.0, 0.0, 0.15, 0.25), (37.0, 0.3, 0.12, 0.2)],
}
OBS_SET = os.environ.get("OBSTACLES", "one")
if OBSTACLE_SETS.get(OBS_SET) is None:
    world.boxes.append(OBST)
else:
    for k, (s_, lat, sz, ht) in enumerate(OBSTACLE_SETS[OBS_SET]):
        _ox, _oy, _ = TR.pose(s_ % TR.length, lat)
        world.boxes.append(sw.Box((_ox - sz / 2, _oy - sz / 2, 0), (_ox + sz / 2, _oy + sz / 2, ht), "obstacle", 51 + k))

# The courtyard render (~0.3 s a frame on the Nano) held the GIL in this process: physics (100 Hz) and the
# planner's commands waited behind it, so the car steered late. There, render in a forked worker process
# (another core); the boxes go along with each request since the test adds / removes the person and barrier.
# RENDER_PROC=1 does the same for the stadium (on a laptop's Docker the threads' GIL handoff made renders ~1 s).
RENDER = None
if os.environ.get("COURSE", "stadium") == "courtyard" or os.environ.get("RENDER_PROC") == "1":
    import multiprocessing as mp

    def _render_worker(conn):
        wrng = np.random.default_rng(5)
        while True:
            req = conn.recv()
            if req is None:
                return
            boxes, x, y, yaw = req
            world.boxes = boxes
            conn.send(world.render(x, y, yaw, CAM, noise=0.003, rng=wrng))

    _parent, _child = mp.get_context("fork").Pipe()
    _proc = mp.get_context("fork").Process(target=_render_worker, args=(_child,), daemon=True)
    _proc.start()
    RENDER = _parent

x0, y0, yaw0 = TR.pose(0.0)
car = {"x": x0, "y": y0, "yaw": yaw0, "v": 0.0, "steer": 0.0}
cmd = {"v": 0.0, "steer": 0.0}
lock = threading.Lock()
wlock = threading.Lock()          # the camera thread and the test both use world.boxes
stop = threading.Event()
rec = {"states": [], "max_out": 0.0, "hit": False, "min_clear": 9.0, "vmax": 0.0, "angle": 0.0, "frames": 0, "moved_off": 0.0}

rclpy.init()
n = rclpy.create_node("nav_sim")
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_publisher(TFMessage, "/tf_static", latched).publish(TFMessage(transforms=sw.static_tfs(CAM)))
pub_tf = n.create_publisher(TFMessage, "/tf", 50)
pub_odom = n.create_publisher(Odometry, "odometry/filtered", 10)
pub_rgb = n.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
pub_info = n.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
pub_depth = n.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
pub_det = n.create_publisher(Detection2DArray, "oak/nn/detections", 10)
pub_inst = n.create_publisher(Image, "oak/nn/instances", 10)
pub_en = n.create_publisher(Bool, "autonomy/enable", 10)


def on_cmd(m):
    with lock:
        cmd["v"], cmd["steer"] = m.drive.speed, m.drive.steering_angle


n.create_subscription(AckermannDriveStamped, "ackermann_cmd", on_cmd, 10)
n.create_subscription(String, "planner/state", lambda m: rec["states"].append((time.monotonic(), json.loads(m.data))), 50)
grids = {}
from nav_msgs.msg import OccupancyGrid  # noqa: E402
for topic in ("costmap/local", "costmap/walls"):
    n.create_subscription(OccupancyGrid, topic, lambda m, t=topic: grids.__setitem__(t, m), latched)
rec["path"] = []


def snapshot(name):
    """picture for debugging: true lines (green), costmap (gray = cost, red = walls), car path (blue)."""
    S, ppm = (28.0, 40) if COURSE == "courtyard" else (10.0, 60)   # square around the origin, px per m
    img = np.full((int(S * ppm), int(S * ppm), 3), 255, np.uint8)
    to_px = lambda x, y: (int((x + S / 2) * ppm), int((S / 2 - y) * ppm))
    for key, col in (("costmap/local", None), ("costmap/walls", (0, 0, 255))):
        g = grids.get(key)
        if g is None:
            continue
        a = np.frombuffer(bytes(g.data), np.int8).reshape(g.info.height, g.info.width)
        for j, i in zip(*np.nonzero(a > (99 if col else 0))):
            x, y = g.info.origin.position.x + (i + 0.5) * g.info.resolution, g.info.origin.position.y + (j + 0.5) * g.info.resolution
            c = col or (int(255 - 2 * a[j, i]),) * 3
            cv2.circle(img, to_px(x, y), 1, c, -1)
    ss = np.linspace(0, TR.length, 400)
    for off in (-TR.half_width, TR.half_width):
        pts = np.array([to_px(*TR.pose(s_, off)[:2]) for s_ in ss], np.int32)
        cv2.polylines(img, [pts], True, (0, 160, 0), 1)
    if len(rec["path"]) > 1:
        cv2.polylines(img, [np.array([to_px(x, y) for x, y in rec["path"]], np.int32)], False, (255, 0, 0), 2)
    for b in world.boxes:
        cv2.rectangle(img, to_px(b.lo[0], b.hi[1]), to_px(b.hi[0], b.lo[1]), (0, 120, 255), -1)
    cv2.imwrite(f"/tmp/nav_sim/{'courtyard_' if COURSE == 'courtyard' else ''}{'night_' if NIGHT else ''}{name}.png", img)
    json.dump([s for _, s in rec["states"]], open(f"/tmp/nav_sim/{name}_states.json", "w"))
ex = MultiThreadedExecutor(3)
ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()


def footprint(x, y, yaw, n_side=6):
    c, s = math.cos(yaw), math.sin(yaw)
    xs = np.concatenate([np.linspace(-REAR, BUMPER, n_side), np.full(n_side, BUMPER), np.linspace(BUMPER, -REAR, n_side), np.full(n_side, -REAR)])
    ys = np.concatenate([np.full(n_side, HALF_W), np.linspace(HALF_W, -HALF_W, n_side), np.full(n_side, -HALF_W), np.linspace(-HALF_W, HALF_W, n_side)])
    return x + c * xs - s * ys, y + s * xs + c * ys


def box_clearance(b, x, y, yaw):
    """smallest distance between the car outline and box b (negative/zero = touching)."""
    fx, fy = footprint(x, y, yaw, 12)
    dx = np.maximum(np.maximum(b.lo[0] - fx, fx - b.hi[0]), 0)
    dy = np.maximum(np.maximum(b.lo[1] - fy, fy - b.hi[1]), 0)
    d = np.hypot(dx, dy)
    inside = (fx > b.lo[0]) & (fx < b.hi[0]) & (fy > b.lo[1]) & (fy < b.hi[1])
    return -1.0 if inside.any() else float(d.min())


def physics():
    dt, k = 0.01, 0
    t_next = time.monotonic()
    prev_ang = math.atan2(car["y"], car["x"])
    while not stop.is_set():
        with lock:
            cv, cs = cmd["v"], cmd["steer"]
        car["v"] += (cv - car["v"]) * min(1.0, dt / 0.15)
        car["steer"] += float(np.clip(cs - car["steer"], -3.0 * dt, 3.0 * dt))
        car["x"] += car["v"] * math.cos(car["yaw"]) * dt
        car["y"] += car["v"] * math.sin(car["yaw"]) * dt
        car["yaw"] += car["v"] * math.tan(car["steer"]) / WB * dt
        ang = math.atan2(car["y"], car["x"])
        rec["angle"] += math.atan2(math.sin(ang - prev_ang), math.cos(ang - prev_ang))
        prev_ang = ang
        rec["vmax"] = max(rec["vmax"], car["v"])
        if k % 20 == 0:
            rec["path"].append((car["x"], car["y"]))
        rec["moved_off"] = max(rec["moved_off"], math.hypot(car["x"] - x0, car["y"] - y0)) if not rec.get("enabled") else rec["moved_off"]
        fx, fy = footprint(car["x"], car["y"], car["yaw"])
        rec["max_out"] = max(rec["max_out"], float(TR.dist_center(fx, fy).max()))
        # obstacles / people only: the courtyard's 212 scenery boxes are all off the track (max_out checks the lines),
        # and testing them 100x a second took the GIL from the camera thread (0.1 fps)
        for b in [b for b in world.boxes if b.kind != "wall"]:
            c = box_clearance(b, car["x"], car["y"], car["yaw"])
            rec["min_clear"] = min(rec["min_clear"], c)
            rec["hit"] |= c <= 0
        if k % 2 == 0:
            st = n.get_clock().now().to_msg()
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = st, "odom", "base_link"
            t.transform.translation.x, t.transform.translation.y = car["x"], car["y"]
            t.transform.rotation.z, t.transform.rotation.w = math.sin(car["yaw"] / 2), math.cos(car["yaw"] / 2)
            pub_tf.publish(TFMessage(transforms=[t]))
            o = Odometry()
            o.header.stamp, o.header.frame_id, o.child_frame_id = st, "odom", "base_link"
            o.pose.pose.position.x, o.pose.pose.position.y = car["x"], car["y"]
            o.pose.pose.orientation = t.transform.rotation
            o.twist.twist.linear.x = car["v"]
            o.twist.twist.angular.z = car["v"] * math.tan(car["steer"]) / WB
            pub_odom.publish(o)
        k += 1
        t_next += dt
        time.sleep(max(0.0, t_next - time.monotonic()))


def camera():
    rng = np.random.default_rng(5)
    while not stop.is_set():
        t0 = time.monotonic()
        st = n.get_clock().now().to_msg()
        with wlock:
            boxes = list(world.boxes)
            kinds = [b.kind for b in boxes]
            if RENDER is None:
                bgr, dep, cls, bid = world.render(car["x"], car["y"], car["yaw"], CAM, noise=0.003, rng=rng)
        if RENDER is not None:                              # waits on the pipe without holding the GIL
            RENDER.send((boxes, car["x"], car["y"], car["yaw"]))
            bgr, dep, cls, bid = RENDER.recv()
        if NIGHT:          # stereo at night: the OAK-D Pro's IR dots keep depth working; a few more holes
            dep[rng.random(dep.shape) < 0.08] = 0
        if rec["frames"] == 40:
            cv2.imwrite(f"/tmp/nav_sim/{'courtyard_' if COURSE == 'courtyard' else ''}{'night' if NIGHT else 'day'}_camera.png", bgr)
        info = CameraInfo(width=CAM.w, height=CAM.h, k=[CAM.fx, 0.0, CAM.cx, 0.0, CAM.fx, CAM.cy, 0.0, 0.0, 1.0])
        info.header.stamp, info.header.frame_id = st, "oak_rgb_camera_optical_frame"
        img = Image(height=CAM.h, width=CAM.w, encoding="bgr8", step=CAM.w * 3, data=bgr.tobytes())
        img.header = info.header
        dimg = Image(height=CAM.h, width=CAM.w, encoding="16UC1", step=CAM.w * 2, data=dep.tobytes())
        dimg.header = info.header
        # the model's output: racetrack instance 1, obstacle instances 2.. (one per box)
        inst = np.zeros((CAM.h, CAM.w), np.uint8)
        inst[cls == sw.TRACK] = 1
        arr = Detection2DArray()
        arr.header = info.header
        labels = {1: "racetrack"}
        for k in np.unique(bid[bid > 0]):
            kind = kinds[k - 1]
            if rng.random() < MISS[kind]:
                continue                                    # the model missed it in this frame (depth still sees it)
            if kind == "person" and rng.random() < PERSON_AS_OBSTACLE:
                kind = "obstacle"
            inst[bid == k] = 1 + k
            labels[1 + int(k)] = kind
        for i, lab in labels.items():
            ys, xs = np.nonzero(inst == i)
            if not len(xs):
                continue
            d = Detection2D(id=str(i))
            d.bbox.center.position.x, d.bbox.center.position.y = float(xs.mean()), float(ys.mean())
            d.bbox.size_x, d.bbox.size_y = float(np.ptp(xs)), float(np.ptp(ys))
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = lab, 0.9
            d.results.append(h)
            arr.detections.append(d)
        small = cv2.resize(inst, (416, 256), interpolation=cv2.INTER_NEAREST)
        im = Image(height=256, width=416, encoding="mono8", step=416, data=small.tobytes())
        im.header = info.header
        for pub, msg in ((pub_info, info), (pub_rgb, img), (pub_depth, dimg), (pub_det, arr), (pub_inst, im)):
            pub.publish(msg)
        rec["frames"] += 1
        time.sleep(max(0.0, 1 / 15 - (time.monotonic() - t0)))


results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def states_since(t):
    return [s for ts, s in rec["states"] if ts >= t]


def hold_enable():          # hold-to-drive (planner enable_hold_s): keep sending while "the button is held"
    while not stop.is_set():
        if rec.get("enabled"):
            pub_en.publish(Bool(data=True))
        time.sleep(0.05)


th = [threading.Thread(target=f, daemon=True) for f in (physics, camera, hold_enable)]
try:
    time.sleep(5.0)
    for x in th:
        x.start()
    # 1. off
    time.sleep(4.0)
    check("autonomy off: car stays", rec["vmax"] < 0.01, f"max speed {rec['vmax']:.3f} m/s, {rec['frames']} camera frames")

    # 2. one lap around the obstacle
    rec["enabled"] = True
    for _ in range(3):
        pub_en.publish(Bool(data=True))
        time.sleep(0.2)
    t_lap = time.monotonic()
    rec["angle"] = 0.0
    while abs(rec["angle"]) < 2 * math.pi and time.monotonic() - t_lap < (240 if COURSE == "courtyard" else 90):
        time.sleep(0.2)
    lap_t = time.monotonic() - t_lap
    snapshot("lap")
    fps = rec["frames"] / (time.monotonic() - t_lap + 4.0)
    check("one full lap", abs(rec["angle"]) >= 2 * math.pi, f"{lap_t:.1f} s for {TR.length:.1f} m = {TR.length / lap_t:.2f} m/s average "
          f"(camera sim {fps:.1f} fps)")
    check("never over a line", rec["max_out"] <= TR.half_width,
          f"car edge at most {rec['max_out']:.3f} m from the track's middle (line at {TR.half_width} m)")
    check("around the obstacle without touching it", not rec["hit"] and rec["min_clear"] > 0.03,
          f"closest {rec['min_clear']:.3f} m")
    check("speed within the limit", rec["vmax"] <= 0.85, f"max {rec['vmax']:.2f} m/s (planner max 0.8)")
    st = states_since(t_lap)
    mpc = sum("mpc" in s.get("why", "") for s in st)
    check("MPC drives (pure pursuit only as fallback)", st and mpc >= 0.8 * sum(s["speed"] > 0 for s in st),
          f"{mpc} of {len(st)} planner updates by MPC; learned track width {st[-1].get('track_w') if st else '?'} m (true {2 * TR.half_width})")

    # 3. a person steps onto the track ahead, stays 8 s, leaves
    ss = np.linspace(0, TR.length, 2000)
    s_car = ss[int(np.argmin([(TR.pose(q)[0] - car["x"]) ** 2 + (TR.pose(q)[1] - car["y"]) ** 2 for q in ss]))]
    px_, py_, _ = TR.pose((s_car + 1.6) % TR.length)
    person = sw.Box((px_ - 0.15, py_ - 0.15, 0), (px_ + 0.15, py_ + 0.15, 1.0), "person", 41)
    with wlock:
        world.boxes.append(person)
    t_p = time.monotonic()
    pmin, backed_p = 9.0, False
    while time.monotonic() - t_p < 8.0:
        pmin = min(pmin, box_clearance(person, car["x"], car["y"], car["yaw"]))
        backed_p |= car["v"] < -0.05
        time.sleep(0.05)
    st = states_since(t_p)
    waited = sum("person" in s.get("why", "") for s in st)
    with wlock:
        world.boxes.remove(person)
    t_go = time.monotonic()
    while time.monotonic() - t_go < 8.0 and car["v"] < 0.2:
        time.sleep(0.05)
    resumed = time.monotonic() - t_go
    snapshot("person")
    check("person: stops before them", pmin >= 0.2, f"closest bumper {pmin:.3f} m (person stop 0.305, obstacle stop 0.155)")
    check("person: waits, doesn't back up toward/around them", not backed_p,
          f"backed up: {backed_p}; {waited} of {len(st)} planner updates said 'person' "
          f"(others: {sorted(set(s.get('why', '')[:30] for s in st if 'person' not in s.get('why', '')))[:3]})")
    check("person leaves: drives on", resumed < 8.0, f"moving again {resumed:.1f} s after they left")
    while time.monotonic() - t_go < 3.0:                # drive a bit before the barrier
        time.sleep(0.05)

    # 4. barrier across the track ahead
    rec["hit"], rec["min_clear"] = False, 9.0
    t_blk = time.monotonic()
    s_now = (math.atan2(car["y"], car["x"]))
    bx = car["x"] + math.cos(car["yaw"]) * 1.4
    by = car["y"] + math.sin(car["yaw"]) * 1.4
    barrier = sw.Box((bx - 0.07, by - 0.8, 0), (bx + 0.07, by + 0.8, 0.3), "obstacle", 33) if abs(math.cos(car["yaw"])) > 0.7 else \
        sw.Box((bx - 0.8, by - 0.07, 0), (bx + 0.8, by + 0.07, 0.3), "obstacle", 33)
    with wlock:
        world.boxes.append(barrier)
    dmin, dmax_after = 9.0, 0.0
    backed = False
    while time.monotonic() - t_blk < 25:
        c = box_clearance(barrier, car["x"], car["y"], car["yaw"])
        dmin = min(dmin, c)
        if any("backing up" in s.get("why", "") for s in states_since(t_blk)):
            backed = True
        if backed:
            dmax_after = max(dmax_after, c)
        time.sleep(0.05)
    st = states_since(t_blk)
    snapshot("barrier")
    check("barrier: stops before it", not rec["hit"] and dmin >= 0.10, f"closest bumper {dmin:.3f} m (stop distance 0.155)")
    check("barrier: backs up to 1.5 ft", backed and dmax_after >= 0.38, f"backed up: {backed}, then {dmax_after:.2f} m away (want ~0.46)")
    last = st[-1]["why"] if st else ""
    check("barrier: then waits (no endless back and forth)", "waiting" in last and abs(car["v"]) < 0.02,
          f"last state '{last}', speed {car['v']:.2f}")
    check("barrier: never over a line", rec["max_out"] <= TR.half_width, f"car edge at most {rec['max_out']:.3f} m from the middle")
finally:
    stop.set()
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    time.sleep(2)
    ex.shutdown()
    n.destroy_node()
    rclpy.try_shutdown()
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if results and all(results) else 1)
