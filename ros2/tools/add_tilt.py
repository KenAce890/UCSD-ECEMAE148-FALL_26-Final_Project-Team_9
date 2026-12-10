#!/usr/bin/env python3
"""Give a splat training set the camera's real roll and pitch, from the recording's IMU (the EKF is flat-ground:
it holds roll 0 and the mounted pitch, but the car rolls 2-4 deg in every corner and pitches over bumps;
measured against COLMAP on dataset 1). Heading and position stay the set's (EKF, drift-corrected or not).

Tilt = the direction of gravity in the camera, tracked from the IMU: the gyro turns it between samples, the
accelerometer pulls it back (time constant --tau), after removing the car's own acceleration (speed change along
the car and the sideways pull in a turn, speed x turn rate, from /odometry/filtered).
  python3 add_tilt.py <bag> <set dir> <out dir> [--tau 1.0] [--shift 0.0]
shift (s): look the tilt up this much later than the frame's stamp.
Writes <out dir>/transforms.json + sparse_pc.ply (rebuilt from depth); images/depth/masks are linked.
"""
import argparse
import json
import math
import os
import struct

import cv2
import numpy as np
import rosbag2_py
import yaml
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from tf2_msgs.msg import TFMessage

ap = argparse.ArgumentParser()
ap.add_argument("bag"); ap.add_argument("set"); ap.add_argument("out")
ap.add_argument("--tau", type=float, default=1.0, help="s: how slowly the accelerometer corrects the gyro")
ap.add_argument("--shift", type=float, default=0.0)
ap.add_argument("--cam-offset-deg", default="0,0,0",
                help="camera mount correction x,y,z deg (camera axes: x right, y down, z forward), measured once "
                     "against COLMAP: estimated = true * R(offset); dataset 1: 1.7,0,1.4")
ap.add_argument("--robot", default="/ws/src/robocar26_bringup/config/robot.yaml")
a = ap.parse_args()
m = json.load(open(os.path.join(a.set, "transforms.json")))
meta = rosbag2_py.Info().read_metadata(a.bag, "mcap")
t0 = meta.starting_time.nanoseconds * 1e-9
T_frames = np.array([f["time"] for f in m["frames"]]) + t0 + a.shift
t_lo, t_hi = T_frames.min() - 5, T_frames.max() + 1


def reader(topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return r


def parse_imu(b):          # sensor_msgs/Imu from CDR bytes (same as ekf_inputs)
    e = "<" if b[1] == 1 else ">"
    sec, nsec = struct.unpack_from(e + "iI", b, 4)
    n = struct.unpack_from(e + "I", b, 12)[0]
    o = ((16 + n - 4 + 7) & ~7) + 4
    return sec + nsec * 1e-9, struct.unpack_from(e + "3d", b, o + 104), struct.unpack_from(e + "3d", b, o + 200)


def quat_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ---- IMU -> color optical frame (oak_node publishes it on /tf_static from the factory calibration)
R_cam_imu = None
r = reader(["/tf_static"])
while r.has_next():
    _, data, _ = r.read_next()
    for tr in deserialize_message(data, TFMessage).transforms:
        if tr.child_frame_id == "oak_imu_frame":
            q = tr.transform.rotation
            R_cam_imu = quat_R(q.x, q.y, q.z, q.w)
            print(f"IMU -> {tr.header.frame_id}: {np.round(R_cam_imu, 3).tolist()}")
if R_cam_imu is None:
    raise SystemExit("no oak_imu_frame on /tf_static in this recording")

# ---- speed and turn rate (EKF), to remove the car's own acceleration
od = []
r = reader(["/odometry/filtered"])
r.seek(int(t_lo * 1e9))
while r.has_next():
    _, data, tn = r.read_next()
    if tn * 1e-9 > t_hi:
        break
    o = deserialize_message(data, Odometry)
    od.append((o.header.stamp.sec + o.header.stamp.nanosec * 1e-9, o.twist.twist.linear.x, o.twist.twist.angular.z))
od = np.array(od)
dv = np.gradient(od[:, 1], od[:, 0])
dv = np.convolve(dv, np.ones(9) / 9, mode="same")             # 30 Hz -> ~0.3 s smoothing

# ---- mount (base -> camera), nominal: only used to turn the car's acceleration into camera axes
g = yaml.safe_load(open(a.robot))["camera"]
p = g["pitch"]
Rp = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
R_base_cam = Rp @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)

imu = []
r = reader(["/oak/imu/data"])
r.seek(int(t_lo * 1e9))
while r.has_next():
    _, data, tn = r.read_next()
    if tn * 1e-9 > t_hi:
        break
    t, gy, ac = parse_imu(data)
    imu.append((t, *gy, *ac))
imu = np.array(imu)
imu = imu[np.argsort(imu[:, 0])]
print(f"IMU samples: {len(imu)}, odometry: {len(od)}")
W = imu[:, 1:4] @ R_cam_imu.T
A = imu[:, 4:7] @ R_cam_imu.T
v = np.interp(imu[:, 0], od[:, 0], od[:, 1])
wz = np.interp(imu[:, 0], od[:, 0], od[:, 2])
ax = np.interp(imu[:, 0], od[:, 0], dv)
a_dyn_base = np.stack([ax, v * wz, np.zeros_like(v)], 1)
A_dyn = a_dyn_base @ R_base_cam                                 # (R_base_cam^T a) for each row
# gyro bias: median over the quietest second
still = np.abs(v) < 0.02
bias = np.median(W[still], axis=0) if still.sum() > 400 else np.zeros(3)
W = W - bias

# ---- gravity direction ("up") in the camera, per IMU sample
up = np.zeros_like(A)
u = A[:400].mean(0)
u /= np.linalg.norm(u)
used = 0
for i in range(len(imu)):
    if i:
        dt = min(0.05, imu[i, 0] - imu[i - 1, 0])
        u = u - np.cross(W[i], u) * dt                        # a fixed world direction seen from a turning camera
        f = A[i] - A_dyn[i]
        nf = np.linalg.norm(f)
        if abs(nf - 9.8) < 1.5:
            k = dt / a.tau
            u = (1 - k) * u + k * f / nf
            used += 1
        u /= np.linalg.norm(u)
    up[i] = u
print(f"accelerometer used for {100 * used / max(1, len(imu)):.0f}% of samples")

GL = np.diag([1.0, -1.0, -1.0, 1.0])
ov = np.radians([float(x) for x in a.cam_offset_deg.split(",")])
th = np.linalg.norm(ov)
if th > 0:
    kx = np.array([[0, -ov[2], ov[1]], [ov[2], 0, -ov[0]], [-ov[1], ov[0], 0]]) / th
    R_fix = (np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * kx @ kx).T          # exp(-offset)
else:
    R_fix = np.eye(3)
frames = []
rolls, pitches = [], []
for f, tf in zip(m["frames"], T_frames):
    j = min(len(imu) - 1, max(0, np.searchsorted(imu[:, 0], tf)))
    uc = up[j]
    zc = np.array([0, 0, 1.0])
    fwd = zc - (zc @ uc) * uc
    fwd /= np.linalg.norm(fwd)
    left = np.cross(uc, fwd)
    R_Wp_cam = np.stack([fwd, left, uc], 0)                    # camera vectors -> (forward-level, left, up)
    C = np.array(f["transform_matrix"]) @ GL                    # camera-to-world, OpenCV axes
    yaw = math.atan2(C[1, 2], C[0, 2])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    C2 = C.copy()
    C2[:3, :3] = Rz @ R_Wp_cam @ R_fix
    g2 = dict(f)
    for k in ("file_path", "depth_file_path", "mask_path"):
        if k in g2:
            g2[k] = os.path.relpath(os.path.join(a.set, g2[k]), a.out)
    g2["transform_matrix"] = (C2 @ GL).round(6).tolist()
    frames.append(g2)
    pitches.append(math.degrees(math.asin(np.clip(C2[2, 2], -1, 1))))
    rolls.append(math.degrees(math.asin(np.clip(-left @ np.array([0, 1.0, 0]), -1, 1))))
print(f"camera pitch {np.median(pitches):+.2f} deg median, {np.std(pitches):.2f} std; "
      f"roll {np.std(rolls):.2f} deg std (range {np.ptp(rolls):.1f})")

os.makedirs(a.out, exist_ok=True)
fx, fy, cx, cy = m["fl_x"], m["fl_y"], m["cx"], m["cy"]
pts, cols = [], []
for g2 in frames:
    dep = cv2.imread(os.path.join(a.out, g2["depth_file_path"]), cv2.IMREAD_UNCHANGED) if "depth_file_path" in g2 else None
    bgr = cv2.imread(os.path.join(a.out, g2["file_path"]))
    if dep is None or bgr is None:
        continue
    H, Wd = dep.shape
    vs, us = np.mgrid[4:H:8, 4:Wd:8]
    z = dep[vs, us] / 1000.0
    ok = (z > 0.3) & (z < 6.0)
    if "mask_path" in g2:
        mk = cv2.imread(os.path.join(a.out, g2["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mk is not None:
            ok &= mk[vs, us] > 0
    X = np.stack([(us[ok] - cx) * z[ok] / fx, (vs[ok] - cy) * z[ok] / fy, z[ok], np.ones(ok.sum())])
    pts.append((np.array(g2["transform_matrix"]) @ GL @ X)[:3].T.astype(np.float32))
    cols.append(bgr[vs[ok], us[ok]][:, ::-1])
Pp, Cc = np.concatenate(pts), np.concatenate(cols)
if len(Pp) > 400_000:
    k = np.random.default_rng(0).choice(len(Pp), 400_000, replace=False)
    Pp, Cc = Pp[k], Cc[k]
with open(os.path.join(a.out, "sparse_pc.ply"), "wb") as fo:
    fo.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(Pp)}\nproperty float x\nproperty float y\n"
             f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    arr = np.zeros(len(Pp), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr["x"], arr["y"], arr["z"] = Pp.T
    arr["r"], arr["g"], arr["b"] = Cc.T
    fo.write(arr.tobytes())
mo = {k: v for k, v in m.items() if k != "frames"}
mo["ply_file_path"] = "sparse_pc.ply"
mo["source"] = dict(mo.get("source", {}), tilt=f"IMU gravity (tau {a.tau} s, shift {a.shift} s, "
                    f"camera offset {a.cam_offset_deg} deg)")
mo["frames"] = frames
json.dump(mo, open(os.path.join(a.out, "transforms.json"), "w"), indent=1)
print(f"wrote {a.out}: {len(frames)} frames, {len(Pp)} starting points")
