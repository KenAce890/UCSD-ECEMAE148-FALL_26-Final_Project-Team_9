#!/usr/bin/env python3
"""Video of a sim run: the car's camera | the costmap with the planner path | status line (planner, speed, steer).
usage (sim_env sourced):  run_video.py RUN_DIR FRAMES_DIR OUT.mp4
  RUN_DIR    ~/sim_runs/LABEL (its bag/ records /costmap/local, /costmap/walls, /planner/path, /planner/state ...)
  FRAMES_DIR robocar_isaac.py --save-frames DIR --save-every 2 (cam_NNNNN_<sec>.<nsec>.jpg, Isaac's stamps)"""
import bisect, glob, json, math, os, sys
import cv2, numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

run, frames_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=os.path.join(run, "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
want = ["/costmap/local", "/costmap/walls", "/planner/path", "/planner/state", "/ackermann_cmd", "/odometry/filtered", "/sim/ground_truth"]
S = {k: ([], []) for k in want}
while r.has_next():
    t, d, ts = r.read_next()
    if t in S:
        S[t][0].append(ts * 1e-9); S[t][1].append(deserialize_message(d, get_message(types[t])))

def at(topic, t):
    ts, ms = S[topic]
    i = bisect.bisect_right(ts, t) - 1
    return ms[i] if i >= 0 else None

def costmap_img(t, size=400):
    g = at("/costmap/local", t)
    if g is None: return np.full((size, size, 3), 128, np.uint8)
    w, h, res = g.info.width, g.info.height, g.info.resolution
    ox, oy = g.info.origin.position.x, g.info.origin.position.y
    a = np.array(g.data, np.int16).reshape(h, w)
    img = np.full((h, w, 3), 255, np.uint8)
    img[a < 0] = (128, 128, 128)
    ramp = (a > 0) & (a < 99)
    shade = (255 - (a.astype(np.float32) / 98 * 170)).clip(60, 255).astype(np.uint8)
    for c in range(3): img[..., c][ramp] = shade[ramp]
    img[a == 70] = (170, 170, 170)
    img[a >= 99] = (50, 50, 50)
    img[a >= 100] = (40, 40, 210)
    gw = at("/costmap/walls", t)
    if gw is not None and gw.info.width == w and gw.info.height == h and abs(gw.info.origin.position.x - ox) < 1e-3:
        img[np.array(gw.data, np.int16).reshape(h, w) >= 100] = (40, 40, 210)
    sc = size / w
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    def px(x, y): return int((x - ox) / res * sc), int((y - oy) / res * sc)
    pth = at("/planner/path", t)
    if pth is not None and pth.poses:
        pts = np.array([px(p.pose.position.x, p.pose.position.y) for p in pth.poses], np.int32)
        cv2.polylines(img, [pts], False, (60, 170, 60), 2)
    o = at("/odometry/filtered", t)
    if o is not None:
        q = o.pose.pose.orientation; yaw = 2 * math.atan2(q.z, q.w)
        cx, cy = px(o.pose.pose.position.x, o.pose.pose.position.y)
        # car outline: 0.48 m long (rear axle at 0.1 m from the back), 0.28 m wide
        corners = [(-0.10, -0.14), (0.38, -0.14), (0.38, 0.14), (-0.10, 0.14)]
        cs = [(cx + (u * math.cos(yaw) - v * math.sin(yaw)) / res * sc, cy + (u * math.sin(yaw) + v * math.cos(yaw)) / res * sc) for u, v in corners]
        cv2.fillPoly(img, [np.array(cs, np.int32)], (210, 120, 30))
    img = cv2.flip(img, 0)                      # grid +y up
    cv2.putText(img, "costmap (8 x 8 m)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img

files = sorted(glob.glob(os.path.join(frames_dir, "cam_*_*.jpg")))
stamps = [float(os.path.basename(f)[:-4].split("_")[2]) for f in files]
if len(files) < 2: sys.exit(f"no frames in {frames_dir}")
fps = max(1.0, (len(stamps) - 1) / (stamps[-1] - stamps[0]))
W, H = 640 + 400, 400 + 56
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
t0 = stamps[0]
for f, t in zip(files, stamps):
    cam = cv2.imread(f)
    frame = np.full((H, W, 3), 255, np.uint8)
    frame[:400, :640] = cv2.resize(cam, (640, 400)); frame[:400, 640:] = costmap_img(t)
    st = at("/planner/state", t); cmd = at("/ackermann_cmd", t)
    why = json.loads(st.data).get("why", "") if st is not None else "planner off"
    v = cmd.drive.speed if cmd is not None else 0.0; d = cmd.drive.steering_angle if cmd is not None else 0.0
    lock = "  FULL LOCK" if abs(d) >= 0.299 else ""
    cv2.putText(frame, f"t {t - t0:5.1f} s   cmd {v:+.2f} m/s   steer {d:+.3f} rad{lock}", (8, 422), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"planner: {why[:80]}", (8, 446), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160), 1, cv2.LINE_AA)
    vw.write(frame)
vw.release()
print(f"wrote {out}: {len(files)} frames, {fps:.1f} fps, {stamps[-1] - t0:.0f} s")
