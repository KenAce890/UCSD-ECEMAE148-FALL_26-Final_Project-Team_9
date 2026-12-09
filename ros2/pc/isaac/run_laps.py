#!/usr/bin/env python3
"""Drive N laps of the Isaac Sim courtyard with our stack and measure them like the real runs.
Needs robocar_isaac.py (Windows) and sim_stack.launch.py (WSL) running on the same ROS_DOMAIN_ID (42).
  python3 run_laps.py --laps 5 --out ~/sim_runs/<label>
- records a bag (planner state, costmap status, gate commands, odometry, the sim's ground truth, ...)
- holds /autonomy/enable true at 20 Hz (hold-to-drive, like the button)
- laps from the true pose's progress along the courtyard centerline (tests/courtyard.npz, aligned to the splat)
- off-track: the car's outline over a line (half width of the track from courtyard.npz); stuck: no progress 60 s
Writes OUT/laps.json (per lap: time, off-track events, reversals) and OUT/bag/."""
import argparse, json, math, os, signal, subprocess, sys, threading, time
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String

ap = argparse.ArgumentParser()
ap.add_argument("--laps", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("--max-lap-s", type=float, default=240.0)
ap.add_argument("--stuck-s", type=float, default=60.0)
ap.add_argument("--align", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "courtyard_align.json"))
ap.add_argument("--courtyard", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "courtyard.npz"))
ap.add_argument("--half-width", type=float, default=0.565,
                help="track half width at the lines: navigation.yaml track_width_m 1.13 / 2 (courtyard.npz says 0.70, too wide); 0 = courtyard.npz")
ap.add_argument("--lines", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "track_dataset1_lines.npz"),
                help="centerline and line distance measured from the real car's frames (tools/track_lines_map.py); "
                     "used instead of courtyard.npz + --half-width when it exists")
a = ap.parse_args()
if os.environ.get("ROS_DOMAIN_ID") == "26": sys.exit("ROS_DOMAIN_ID 26 is the real car's: source ros2/pc/sim_env.sh")
os.makedirs(a.out, exist_ok=True)

if os.path.exists(a.lines):
    # the courtyard.npz centerline (ICP-aligned) was 0.16 m off the real dashes typically, up to 0.48 m in the
    # planter U-turn: off-track events counted against it were wrong. This one is the dashes the real car's line
    # finder saw, and HWS the line-center distance from them at each point (median 0.64 m).
    Lz = np.load(a.lines); C = Lz["center"]; HWS = Lz["half_width"]
else:
    z = np.load(a.courtyard); A = json.load(open(a.align))["courtyard_to_world"]
    C = (np.array(A["R"]) @ z["center"].T).T + np.array(A["t"])
    HWS = np.full(len(C), a.half_width or float(z["half_width"]))
seg = np.diff(np.vstack([C, C[:1]]), axis=0); S = np.r_[0, np.cumsum(np.hypot(*seg.T))]; LEN = S[-1]
HW = float(np.median(HWS))
LENGTH, WIDTH, BUMPER = 0.483, 0.279, 0.419          # robot.yaml
REAR = LENGTH - BUMPER

def project(x, y, idx=False):
    """-> (s along the centerline, signed lateral offset +left[, centerline index])."""
    p = np.array([x, y]); d = p - C; t = np.clip(np.einsum("ij,ij->i", d, seg) / np.einsum("ij,ij->i", seg, seg), 0, 1)
    q = C + seg * t[:, None]; k = int(np.argmin(np.hypot(*(p - q).T)))
    n = np.array([-seg[k, 1], seg[k, 0]]) / np.hypot(*seg[k])
    out = (S[k] + t[k] * np.hypot(*seg[k]), float((p - q[k]) @ n))
    return out + (k,) if idx else out

def outline_max_offset(x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    pts = [(x + c * dx - s_ * dy, y + s_ * dx + c * dy) for dx in (-REAR, BUMPER) for dy in (-WIDTH / 2, WIDTH / 2)]
    """how far the car's outline reaches past the line center (> 0 = a corner over the line)"""
    best = -9.0
    for px, py in pts:
        _, lat, k = project(px, py, idx=True)
        best = max(best, abs(lat) - HWS[k])
    return best

topics = ["/planner/state", "/costmap/status", "/costmap/local", "/costmap/walls", "/planner/path", "/obstacles/points", "/obstacles/floor", "/ackermann_cmd", "/odom", "/odometry/filtered", "/sim/ground_truth",
          "/sim/status", "/speed_limit", "/obstacles/nearest", "/autonomy/enable", "/drive_gate/state", "/imu/yaw"]
bag = subprocess.Popen(["ros2", "bag", "record", "-s", "mcap", "-o", os.path.join(a.out, "bag"), *topics],
                       stdout=open(os.path.join(a.out, "record.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)

rclpy.init(); n = rclpy.create_node("run_laps")
st = {"truth": None, "cmd_v": 0.0, "state": None, "status": None}
n.create_subscription(Odometry, "sim/ground_truth", lambda m: st.__setitem__("truth", m), 10)
n.create_subscription(AckermannDriveStamped, "ackermann_cmd", lambda m: st.__setitem__("cmd_v", m.drive.speed), 10)
n.create_subscription(String, "planner/state", lambda m: st.__setitem__("state", json.loads(m.data)), 10)
n.create_subscription(String, "sim/status", lambda m: st.__setitem__("status", json.loads(m.data)), 10)
pub_en = n.create_publisher(Bool, "autonomy/enable", 10)
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
hold = threading.Event()
def holder():
    while True:
        if hold.is_set(): pub_en.publish(Bool(data=True))
        time.sleep(0.05)
threading.Thread(target=holder, daemon=True).start()

t_wait = time.monotonic()
while st["truth"] is None and time.monotonic() - t_wait < 120: time.sleep(0.2)
if st["truth"] is None: sys.exit("no /sim/ground_truth: is robocar_isaac.py running on this domain?")
time.sleep(3.0)                                   # EKF: stand still ~1 s first (gyro bias, up from gravity)
# the planner publishes /planner/state only while enabled (its tick returns early when off), so enable first
hold.set(); t_wait = time.monotonic()
while st["state"] is None and time.monotonic() - t_wait < 30: time.sleep(0.2)
if st["state"] is None: sys.exit("no /planner/state 30 s after enabling: is sim_stack.launch.py running?")
print(f"ready: sim {st['status']}, track {LEN:.1f} m, half width {HW} m", flush=True)

def pose():
    m = st["truth"]; q = m.pose.pose.orientation
    return m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)

laps, cur = [], None
x, y, yaw = pose(); s0, _ = project(x, y); prog = 0.0; s_prev = s0
t_start = time.monotonic(); t_lap = t_start; best_prog, t_best = 0.0, t_start
off, off_now, rev, rev_prev, max_off = 0, False, 0, False, 0.0
hold.set()
reason = "done"
try:
    while len(laps) < a.laps:
        time.sleep(0.05)
        x, y, yaw = pose(); s_, lat = project(x, y)
        ds = (s_ - s_prev + LEN / 2) % LEN - LEN / 2; s_prev = s_; prog += ds
        mo = outline_max_offset(x, y, yaw); max_off = max(max_off, mo)
        if mo > 0 and not off_now: off += 1
        off_now = mo > 0
        r = st["cmd_v"] < -0.05
        if r and not rev_prev: rev += 1
        rev_prev = r
        if prog > best_prog + 0.05: best_prog, t_best = prog, time.monotonic()
        if prog >= (len(laps) + 1) * LEN:
            now = time.monotonic()
            laps.append({"lap": len(laps) + 1, "time_s": round(now - t_lap, 1), "off_track_events": off, "reversals": rev,
                         "max_outline_past_line_m": round(max_off, 3)})
            print(f"lap {len(laps)}: {now - t_lap:.1f} s, off-track {off}, reversals {rev}, outline up to {max_off:.2f} m past the line center", flush=True)
            t_lap, off, rev, max_off = now, 0, 0, 0.0
        if time.monotonic() - t_best > a.stuck_s: reason = f"stuck: no progress for {a.stuck_s:.0f} s at s={s_:.1f}"; break
        if time.monotonic() - t_lap > a.max_lap_s: reason = f"lap over {a.max_lap_s:.0f} s at s={s_:.1f}"; break
except KeyboardInterrupt:
    reason = "interrupted"
hold.clear()
for _ in range(10): pub_en.publish(Bool(data=False)); time.sleep(0.05)
res = {"laps_completed": len(laps), "laps": laps, "end": reason, "partial_lap": {"progress_m": round(prog - len(laps) * LEN, 1),
       "off_track_events": off, "reversals": rev, "time_s": round(time.monotonic() - t_lap, 1)}, "drive_s": round(time.monotonic() - t_start, 1)}
json.dump(res, open(os.path.join(a.out, "laps.json"), "w"), indent=1)
print(json.dumps(res), flush=True)
os.killpg(bag.pid, signal.SIGINT); bag.wait(timeout=20)
rclpy.try_shutdown()
