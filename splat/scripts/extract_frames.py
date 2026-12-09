"""Pick keyframes from a robocar bag and write them in the layout the splat pipeline expects.
A new keyframe slot opens every --step_m metres of travel or --step_deg degrees of yaw (from /odometry/filtered);
inside each slot the sharpest RGB frame (variance of Laplacian) is kept, with its aligned depth.
Writes OUT/images/frame_NNNNN.jpg, OUT/depth/frame_NNNNN.png (uint16 mm), OUT/camera.json, OUT/frames.csv,
and OUT/contact_sheet.jpg.
usage: extract_frames.py TAR OUT [--step_m 0.12] [--step_deg 5]"""
import argparse, collections, json, os
import numpy as np, cv2
from bagio import open_bag, iter_msgs

ap = argparse.ArgumentParser()
ap.add_argument("tar"); ap.add_argument("out")
ap.add_argument("--step_m", type=float, default=0.12); ap.add_argument("--step_deg", type=float, default=5.0)
a = ap.parse_args()
os.makedirs(f"{a.out}/images", exist_ok=True); os.makedirs(f"{a.out}/depth", exist_ok=True)

reader, ts = open_bag(a.tar)
stamp = lambda h: h.stamp.sec * 1_000_000_000 + h.stamp.nanosec

# ---- odometry -> slot index as a function of time ----
ot, oxy, oyaw = [], [], []
for _, _, m in iter_msgs(reader, ts, ["/odometry/filtered"]):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    ot.append(stamp(m.header)); oxy.append((p.x, p.y, p.z))
    oyaw.append(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
ot, oxy = np.array(ot), np.array(oxy)
dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(oxy[:, :2], axis=0), axis=1))])
yaw = np.unwrap(np.array(oyaw))
turn = np.concatenate([[0], np.cumsum(np.abs(np.diff(yaw)))])
# a slot advances with travelled distance OR accumulated turning, whichever is faster
progress = np.maximum(dist / a.step_m, np.degrees(turn) / a.step_deg)
print(f"odometry: {len(ot)} msgs, {dist[-1]:.1f} m, {np.degrees(turn[-1]):.0f} deg turned -> ~{int(progress[-1])} slots")

# ---- camera calibration ----
for _, _, m in iter_msgs(reader, ts, ["/oak/rgb/camera_info"]):
    cam = {"width": m.width, "height": m.height, "K": np.array(m.k).reshape(3, 3).tolist(), "D": list(m.d),
           "distortion_model": m.distortion_model, "frame_id": m.header.frame_id}
    break
json.dump(cam, open(f"{a.out}/camera.json", "w"), indent=1)

# ---- one pass over RGB + depth ----
depth_buf = collections.OrderedDict()   # stamp -> depth message bytes (recent only)
best, cur_slot, rows, n_rgb = None, None, [], 0


def flush(b):
    """write the kept frame of a finished slot (needs its depth to have arrived)"""
    st, sharp, img = b
    near = min(depth_buf, key=lambda s: abs(s - st)) if depth_buf else None
    if near is None or abs(near - st) > 15_000_000:
        return False
    i = len(rows)
    cv2.imwrite(f"{a.out}/images/frame_{i:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    d = np.frombuffer(depth_buf[near], np.uint16).reshape(cam["height"], cam["width"])
    cv2.imwrite(f"{a.out}/depth/frame_{i:05d}.png", d)
    k = np.searchsorted(ot, st).clip(1, len(ot) - 1)
    rows.append((i, st, round(sharp, 1), *np.round(oxy[k], 4), round(float(yaw[k]), 4), round(float(dist[k]), 3)))
    return True


pending, dropped = [], 0
for topic, _, m in iter_msgs(reader, ts, ["/oak/rgb/image_raw", "/oak/stereo/image_raw"]):
    st = stamp(m.header)
    if topic.endswith("stereo/image_raw"):
        depth_buf[st] = bytes(m.data)
        while len(depth_buf) > 90: depth_buf.popitem(last=False)
        # retry slots that were waiting for their depth frame
        still = []
        for b in pending:
            if not flush(b):
                if st - b[0] < 200_000_000: still.append(b)
                else: dropped += 1
        pending = still
        continue
    n_rgb += 1
    slot = int(np.interp(st, ot, progress))
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
    sharp = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    if slot != cur_slot:
        if best is not None and not flush(best):
            pending.append(best)
        cur_slot, best = slot, None
    if best is None or sharp > best[1]:
        best = (st, sharp, img.copy())
    if n_rgb % 2000 == 0:
        print(f"  rgb {n_rgb}  keyframes {len(rows)}", flush=True)
if best is not None and not flush(best): pending.append(best)

with open(f"{a.out}/frames.csv", "w") as f:
    f.write("idx,stamp_ns,sharpness,odom_x,odom_y,odom_z,odom_yaw,odom_dist\n")
    for r in rows: f.write(",".join(map(str, r)) + "\n")
print(f"rgb frames read {n_rgb}; keyframes written {len(rows)}; dropped (no depth within 15 ms) {dropped + len(pending)}")
sh = np.array([r[2] for r in rows]); print(f"sharpness of kept frames: median {np.median(sh):.0f}, 5th pct {np.percentile(sh, 5):.0f}")

# ---- contact sheet: 16 frames evenly spread over the run ----
pick = np.linspace(0, len(rows) - 1, 16).astype(int)
tiles = [cv2.putText(cv2.imread(f"{a.out}/images/frame_{i:05d}.jpg"), f"{i}", (10, 30), 0, 1, (0, 255, 255), 2)
         for i in pick]
cv2.imwrite(f"{a.out}/contact_sheet.jpg", cv2.resize(np.vstack([np.hstack(tiles[r * 4:r * 4 + 4]) for r in range(4)]),
                                                     (1280, 800)))
