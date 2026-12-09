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
ap.add_argument("--half-width", type=float, default=0.0, help="track half width at the lines (default: courtyard.npz)")
a = ap.parse_args()
if os.environ.get("ROS_DOMAIN_ID") == "26": sys.exit("ROS_DOMAIN_ID 26 is the real car's: source ros2/pc/sim_env.sh")
os.makedirs(a.out, exist_ok=True)

z = np.load(a.courtyard); A = json.load(open(a.align))["courtyard_to_world"]
C = (np.array(A["R"]) @ z["center"].T).T + np.array(A["t"])
seg = np.diff(np.vstack([C, C[:1]]), axis=0); S = np.r_[0, np.cumsum(np.hypot(*seg.T))]; LEN = S[-1]
HW = a.half_width or float(z["half_width"])
LENGTH, WIDTH, BUMPER = 0.483, 0.279, 0.419          # robot.yaml
REAR = LENGTH - BUMPER

def project(x, y):
    """-> (s along the centerline, signed lateral offset +left)."""
    p = np.array([x, y]); d = p - C; t = np.clip(np.einsum("ij,ij->i", d, seg) / np.einsum("ij,ij->i", seg, seg), 0, 1)
    q = C + seg * t[:, None]; k = int(np.argmin(np.hypot(*(p - q).T)))
    n = np.array([-seg[k, 1], seg[k, 0]]) / np.hypot(*seg[k])
    return S[k] + t[k] * np.hypot(*seg[k]), float((p - q[k]) @ n)

def outline_max_offset(x, y, yaw):
    c, s_ = math.cos(yaw), math.sin(yaw)
    pts = [(x + c * dx - s_ * dy, y + s_ * dx + c * dy) for dx in (-REAR, BUMPER) for dy in (-WIDTH / 2, WIDTH / 2)]
    return max(abs(project(px, py)[1]) for px, py in pts)

topics = ["/planner/state", "/costmap/status", "/costmap/local", "/costmap/walls", "/planner/path", "/ackermann_cmd", "/odom", "/odometry/filtered", "/sim/ground_truth",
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
        if mo > HW and not off_now: off += 1
        off_now = mo > HW
        r = st["cmd_v"] < -0.05
        if r and not rev_prev: rev += 1
        rev_prev = r
        if prog > best_prog + 0.05: best_prog, t_best = prog, time.monotonic()
        if prog >= (len(laps) + 1) * LEN:
            now = time.monotonic()
            laps.append({"lap": len(laps) + 1, "time_s": round(now - t_lap, 1), "off_track_events": off, "reversals": rev,
                         "max_outline_offset_m": round(max_off, 3)})
            print(f"lap {len(laps)}: {now - t_lap:.1f} s, off-track {off}, reversals {rev}, outline up to {max_off:.2f} m from center", flush=True)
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
