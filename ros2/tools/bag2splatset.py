#!/usr/bin/env python3
"""Recording -> nerfstudio-format splat training set (for ~/splat_pipeline/train_splat.py, or nerfstudio on the PC).
Run inside the car container:
  python3 /ws/tools/bag2splatset.py BAG OUT [--start S] [--end S] [--step-m 0.25] [--step-deg 6] [--max-frames 400]
- poses: /odometry/filtered (EKF: wheels + IMU yaw + VO) at each color frame, camera mount from robot.yaml
- color + depth undistorted with the camera's own focal length (fx = fy: no stretch, full detail in the middle;
  the wide lens' outer rim is cut off)
- a keyframe each step-m of driving or step-deg of turning; parked stretches add nothing
- people masked out of the training (mask_path, 0 = ignore), from the deployed model (ONNX Runtime on the T7),
  and left out of the starting point cloud (sparse_pc.ply: colored points from the keyframes' depth)
Times are seconds from the start of the recording."""
import argparse, json, math, os, sys
import cv2, numpy as np, yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry

ap = argparse.ArgumentParser()
ap.add_argument("bag"); ap.add_argument("out")
ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=1e9)
ap.add_argument("--step-m", type=float, default=0.25); ap.add_argument("--step-deg", type=float, default=6.0)
ap.add_argument("--max-frames", type=int, default=400)
ap.add_argument("--model", default="/data/models/robocar26_yolo11n_seg_256x416.onnx")
ap.add_argument("--robot", default="/ws/src/robocar26_bringup/config/robot.yaml")
a = ap.parse_args()
for d in ("images", "depth", "masks"):
    os.makedirs(os.path.join(a.out, d), exist_ok=True)

# ---- people masks: the deployed model (same decoding as the camera node)
sys.path.append("/data/pylib")
import onnxruntime as ort
from robocar26_perception.yolo_seg import NN_H, NN_W, PERSON, decode_seg
so = ort.SessionOptions(); so.intra_op_num_threads = 4
net = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"]); inp = net.get_inputs()[0].name
def people_mask(bgr):
    blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (NN_W, NN_H)), 1 / 255.0, swapRB=True)
    o = net.run(None, {inp: blob}); out0 = [x for x in o if x.ndim == 3][0]; out1 = [x for x in o if x.ndim == 4][0]
    m = np.zeros((NN_H, NN_W), np.uint8)
    for c, s, box, mk in decode_seg(out0, out1, 0.25, 0.45, 0.62):
        if c == PERSON: m[mk > 0] = 1
    m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0          # people move: generous margin

# ---- camera mount (base_link -> optical frame), OpenCV convention
g = yaml.safe_load(open(a.robot))["camera"]
p = g["pitch"]
Rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])   # + = nose down
R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)                                # optical axes in body
T_base_cam = np.eye(4); T_base_cam[:3, :3] = Rp @ R_opt; T_base_cam[:3, 3] = [g["x"], g["y"], g["z"]]
GL = np.diag([1, -1, -1, 1.0])

def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

# ---- pass 1: EKF poses for the whole range (small topic)
def reader(topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=topics)); return r
meta = rosbag2_py.Info().read_metadata(a.bag, "mcap")
t0 = meta.starting_time.nanoseconds * 1e-9
r = reader(["/odometry/filtered", "/oak/rgb/camera_info"])
r.seek(int((t0 + max(0.0, a.start - 2)) * 1e9))
od, info = [], None
while r.has_next():
    topic, data, tn = r.read_next()
    if tn * 1e-9 > t0 + a.end + 2: break
    if topic == "/oak/rgb/camera_info":
        if info is None: info = deserialize_message(data, CameraInfo)
        continue
    m = deserialize_message(data, Odometry)
    pp, q = m.pose.pose.position, m.pose.pose.orientation
    od.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, pp.x, pp.y, pp.z, q.x, q.y, q.z, q.w))
od = np.array(od); print(f"EKF poses: {len(od)}", flush=True)
def pose_at(t):
    i = np.searchsorted(od[:, 0], t)
    if i <= 0 or i >= len(od) or od[i, 0] - od[i - 1, 0] > 0.2: return None
    j = i if (od[i, 0] - t) < (t - od[i - 1, 0]) else i - 1          # nearest (30 Hz: <17 ms away)
    T = np.eye(4); T[:3, :3] = quat_R(od[j, 4:8]); T[:3, 3] = od[j, 1:4]; return T

# ---- undistortion with the camera's own focal length (fx = fy)
K = np.array(info.k).reshape(3, 3); D = np.array(info.d); W, H = info.width, info.height
newK = K.copy()
mx, my = cv2.initUndistortRectifyMap(K, D, None, newK, (W, H), cv2.CV_32FC1)

# ---- pass 2: color + depth (paired by stamp), keyframes by motion
r = reader(["/oak/rgb/image_raw", "/oak/stereo/image_raw"])
r.seek(int((t0 + a.start) * 1e9))
pend_c, pend_d = {}, {}
frames, pts, cols = [], [], []
last = None; npeople = 0
def stamp(m): return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
while r.has_next() and len(frames) < a.max_frames:
    topic, data, tn = r.read_next()
    if tn * 1e-9 > t0 + a.end: break
    m = deserialize_message(data, Image)
    (pend_c if topic == "/oak/rgb/image_raw" else pend_d)[stamp(m)] = m
    common = set(pend_c) & set(pend_d)
    for s in sorted(common):
        c, d = pend_c.pop(s), pend_d.pop(s)
        Tb = pose_at(s * 1e-9)
        if Tb is None: continue
        if last is not None:
            dpos = np.linalg.norm(Tb[:3, 3] - last[:3, 3])
            dang = math.degrees(math.acos(np.clip((np.trace(last[:3, :3].T @ Tb[:3, :3]) - 1) / 2, -1, 1)))
            if dpos < a.step_m and dang < a.step_deg: continue
        last = Tb
        bgr = np.frombuffer(c.data, np.uint8).reshape(c.height, c.width, -1)[..., :3]
        dep = np.frombuffer(d.data, np.uint16).reshape(d.height, d.width)
        bgr = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR); dep = cv2.remap(dep, mx, my, cv2.INTER_NEAREST)
        ppl = people_mask(bgr); npeople += bool(ppl.any())
        dep = dep.copy(); dep[ppl] = 0
        n = len(frames); name = f"frame_{n:05d}"
        cv2.imwrite(f"{a.out}/images/{name}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(f"{a.out}/depth/{name}.png", dep)
        cv2.imwrite(f"{a.out}/masks/{name}.png", np.where(ppl, 0, 255).astype(np.uint8))
        Tc = Tb @ T_base_cam
        frames.append({"file_path": f"images/{name}.jpg", "depth_file_path": f"depth/{name}.png",
                       "mask_path": f"masks/{name}.png", "transform_matrix": (Tc @ GL).round(6).tolist(),
                       "time": round(s * 1e-9 - t0, 3)})
        # starting points: every 8th pixel with depth 0.3-6 m
        vs, us = np.mgrid[4:H:8, 4:W:8]; z = dep[vs, us] / 1000.0; ok = (z > 0.3) & (z < 6.0)
        X = np.stack([(us[ok] - newK[0, 2]) * z[ok] / newK[0, 0], (vs[ok] - newK[1, 2]) * z[ok] / newK[1, 1], z[ok], np.ones(ok.sum())])
        pts.append((Tc @ X)[:3].T.astype(np.float32)); cols.append(bgr[vs[ok], us[ok]][:, ::-1])
        if n % 50 == 0: print(f"keyframe {n} at t={s*1e-9-t0:.0f} s", flush=True)
    for pend in (pend_c, pend_d):           # drop unpaired leftovers older than 1 s
        for s in [s for s in pend if s < tn - 10**9]: pend.pop(s)

P = np.concatenate(pts); C = np.concatenate(cols)
if len(P) > 400_000:
    k = np.random.default_rng(0).choice(len(P), 400_000, replace=False); P, C = P[k], C[k]
with open(f"{a.out}/sparse_pc.ply", "wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
            f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    arr = np.zeros(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr["x"], arr["y"], arr["z"] = P.T; arr["r"], arr["g"], arr["b"] = C.T; f.write(arr.tobytes())
json.dump({"camera_model": "OPENCV", "fl_x": float(newK[0, 0]), "fl_y": float(newK[1, 1]), "cx": float(newK[0, 2]),
           "cy": float(newK[1, 2]), "w": W, "h": H, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
           "ply_file_path": "sparse_pc.ply", "source": {"bag": a.bag, "start": a.start, "end": a.end, "poses": "EKF /odometry/filtered"},
           "frames": frames}, open(f"{a.out}/transforms.json", "w"), indent=1)
traj = np.array([np.array(f["transform_matrix"])[:3, 3] for f in frames])
print(f"done: {len(frames)} keyframes ({npeople} with people masked), {len(P)} start points, "
      f"camera path spans x {np.ptp(traj[:,0]):.1f} m, y {np.ptp(traj[:,1]):.1f} m -> {a.out}", flush=True)
