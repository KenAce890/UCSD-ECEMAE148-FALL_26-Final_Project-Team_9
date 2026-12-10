#!/usr/bin/env python3
"""Video of a recorded drive, straight from the recording (no replay, no ROS graph): what the car saw and did.

    bag_video.py BAG OUT.mp4 [START_S] [DURATION_S]        (inside the robocar26 container)

Left: the camera with every object the model found outlined (polygon of its instance mask), labelled with its class,
confidence and distance (median stereo depth over the mask, metres from the camera). Right: the costmap the car drove
on (recorded /costmap/local), car-up, 5 m, with the planner's path. Bottom: planner mode, reason, speed, steering.
Needs a recording with /costmap/local (record.sh /costmap/local ...); 10 frames per second of drive.
"""
import json, math, sys
import numpy as np, cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

BAG, OUT = sys.argv[1], sys.argv[2]
START = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
DUR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
CW, CH, MS, VIEW_M = 640, 400, 400, 5.0
COL = {"racetrack": (60, 200, 60), "obstacle": (0, 140, 255), "person": (40, 40, 230)}   # bgr
TOPICS = ["/oak/rgb/image_raw", "/oak/stereo/image_raw", "/oak/nn/instances", "/oak/nn/detections",
          "/costmap/local", "/planner/path", "/planner/state", "/odometry/filtered"]


def cost_colors(d):
    img = np.full(d.shape + (3,), 235, np.uint8)
    img[d < 0] = (70, 70, 70)
    ramp = (d > 0) & (d < 99) & (d != 70)
    t = (d[ramp].astype(np.float32) / 98.0)[:, None]
    img[ramp] = ((1 - t) * np.array([180, 235, 255]) + t * np.array([0, 120, 255])).astype(np.uint8)
    img[d == 70] = (200, 120, 200)
    img[d == 99] = (40, 60, 230)
    img[d >= 100] = (20, 20, 20)
    return img


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def label(img, txt, p, col):
    (w, h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x, y = int(min(max(p[0], 0), img.shape[1] - w - 4)), int(min(max(p[1], h + 4), img.shape[0] - 2))
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 3), col, -1)
    cv2.putText(img, txt, (x + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def camera(rgb, depth, inst, dets):
    cam = cv2.resize(np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3), (CW, CH))
    if inst is None or dets is None:
        return cam, []
    ins = cv2.resize(np.frombuffer(inst.data, np.uint8).reshape(inst.height, inst.width), (CW, CH), interpolation=cv2.INTER_NEAREST)
    dep = None
    if depth is not None:
        dep = cv2.resize(np.frombuffer(depth.data, np.uint16).reshape(depth.height, depth.width), (CW, CH), interpolation=cv2.INTER_NEAREST)
    over, outlines, found = cam.copy(), [], []
    for d in sorted(dets.detections, key=lambda d: d.results[0].hypothesis.class_id != "racetrack"):
        cls, score, k = d.results[0].hypothesis.class_id, d.results[0].hypothesis.score, int(d.id)
        m = (ins == k).astype(np.uint8)
        if m.sum() < 20:
            continue
        col = COL.get(cls, (200, 200, 200))
        over[m > 0] = col
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [cv2.approxPolyDP(c, 2.0, True) for c in cs if cv2.contourArea(c) > 15]
        txt = f"{cls} {score:.2f}"
        if dep is not None and cls != "racetrack":
            z = dep[m > 0]; z = z[(z > 60) & (z < 10000)]
            if len(z) >= 15:
                txt += f"  {np.median(z) / 1000:.2f} m"
                found.append(f"{cls} {np.median(z) / 1000:.2f} m")
        outlines.append((cs, col, txt))
    cam = cv2.addWeighted(cam, 0.65, over, 0.35, 0)
    for cs, col, txt in outlines:
        cv2.polylines(cam, cs, True, col, 2, cv2.LINE_AA)
        if cs:
            x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
            label(cam, txt, (x, y - 2), col)
    return cam, found


def costmap(grid, odom, path):
    panel = np.full((MS, MS, 3), 50, np.uint8)
    s = MS / VIEW_M
    if grid is not None and odom is not None:
        p = odom.pose.pose; q = p.orientation
        x, y = p.position.x, p.position.y
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        g = grid; d = np.array(g.data, np.int8).reshape(g.info.height, g.info.width).astype(np.int16)
        res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
        A = np.array([[math.sin(yaw), -math.cos(yaw)], [-math.cos(yaw), -math.sin(yaw)]]) * s
        M = np.zeros((2, 3)); M[:, 0] = A @ [res, 0]; M[:, 1] = A @ [0, res]
        M[:, 2] = A @ [ox + 0.5 * res - x, oy + 0.5 * res - y] + [MS / 2, MS * 0.7]
        panel = cv2.warpAffine(cost_colors(d), M, (MS, MS), flags=cv2.INTER_NEAREST, borderValue=(50, 50, 50))
        if path is not None and len(path.poses) > 1:
            pts = np.array([[q.pose.position.x, q.pose.position.y] for q in path.poses])
            uv = (A @ (pts - [x, y]).T).T + [MS / 2, MS * 0.7]
            cv2.polylines(panel, [uv.astype(np.int32)], False, (255, 200, 0), 2, cv2.LINE_AA)
    cx, cy = MS / 2, MS * 0.7
    cv2.rectangle(panel, (int(cx - 0.14 * s), int(cy - 0.37 * s)), (int(cx + 0.14 * s), int(cy + 0.11 * s)), (255, 80, 0), 2)
    cv2.putText(panel, "costmap the car used (car up, 5 m) + planner path", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main():
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=BAG, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types() if t.name in TOPICS}
    r.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    last = {}; inst_q = {}; t0 = None; t_frame = -1.0; n = 0
    vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (CW + MS, CH + 44))
    while r.has_next():
        topic, data, t_ns = r.read_next()
        t = t_ns * 1e-9
        t0 = t if t0 is None else t0
        if t - t0 > START + DUR:
            break
        if topic != "/oak/rgb/image_raw":
            if topic in ("/oak/nn/instances", "/oak/nn/detections") or t - t0 >= START - 2:
                m = deserialize_message(data, types[topic])
                if topic in ("/oak/nn/instances", "/oak/nn/detections"):   # pair the two by stamp
                    e = inst_q.setdefault(stamp(m), {}); e[topic] = m
                    if len(e) == 2:
                        last["pair"] = (e["/oak/nn/instances"], e["/oak/nn/detections"])
                        for k in [k for k in inst_q if k <= stamp(m)]:
                            del inst_q[k]
                else:
                    last[topic] = m
            continue
        if t - t0 < START or t - t_frame < 0.099:
            continue
        t_frame = t
        rgb = deserialize_message(data, types[topic])
        inst, dets = last.get("pair", (None, None))
        cam, found = camera(rgb, last.get("/oak/stereo/image_raw"), inst, dets)
        cv2.putText(cam, "camera + model: polygon, class, confidence, distance from camera", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        panel = costmap(last.get("/costmap/local"), last.get("/odometry/filtered"), last.get("/planner/path"))
        st = {}
        if "/planner/state" in last:
            try: st = json.loads(last["/planner/state"].data)
            except Exception: pass
        bar = np.full((44, CW + MS, 3), 25, np.uint8)
        txt = f"{t - t0:6.1f} s  {st.get('mode', '')}: {str(st.get('why', ''))[:60]}   speed {st.get('speed', 0)}  steer {st.get('steer', 0)}"
        cv2.putText(bar, txt, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        vw.write(np.vstack([np.hstack([cam, panel]), bar])); n += 1
    vw.release(); print("frames", n)


if __name__ == "__main__":
    main()
