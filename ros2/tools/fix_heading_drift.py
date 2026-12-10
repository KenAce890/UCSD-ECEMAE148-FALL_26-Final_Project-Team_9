#!/usr/bin/env python3
"""Remove the EKF's slow heading drift from a splat training set (bag2splatset output), so repeated laps line up.

On the track the EKF's heading creeps (dataset 1: -0.055 deg/s, 34 deg over 10 minutes - a gyro bias left over
after calibration), so every lap is drawn a few degrees rotated from the last; the splat then sees the same wall
from conflicting places and comes out smeared and ghosted. This finds the steady drift rate w (heading error =
w * time) that makes the laps lie on top of each other, then rewrites the set with corrected poses:
  heading:  every camera turned by -w * t about the vertical
  position: re-integrated from the recorded steps, each step turned by -w * t
  starting point cloud (sparse_pc.ply): rebuilt from the keyframes' depth images with the corrected poses
Images, depth and masks are linked, not copied.

  python3 fix_heading_drift.py <set dir> <out dir> [--rate DEG_PER_S]    (rate: skip the search)
Prints the lap overlap before/after (median distance from each frame to the nearest frame of another lap).
Needs a run with repeated laps (or other revisits) unless --rate is given.
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("set"); ap.add_argument("out")
ap.add_argument("--rate", type=float, default=None, help="deg/s; default: found from the lap overlap")
ap.add_argument("--max-rate", type=float, default=0.3, help="deg/s searched either way")
ap.add_argument("--revisit-m", type=float, default=15.0, help="frames this far apart along the path = another lap")
a = ap.parse_args()

m = json.load(open(os.path.join(a.set, "transforms.json")))
F = m["frames"]
T = np.array([f["time"] for f in F], float)
C = np.array([f["transform_matrix"] for f in F], float)          # camera to world, OpenGL axes
P = C[:, :3, 3]
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]


def corrected(w):
    th = w * T
    dP = np.diff(P, axis=0)
    thm = 0.5 * (th[1:] + th[:-1])
    c, s = np.cos(-thm), np.sin(-thm)
    dQ = dP.copy()
    dQ[:, 0], dQ[:, 1] = c * dP[:, 0] - s * dP[:, 1], s * dP[:, 0] + c * dP[:, 1]
    return np.vstack([P[:1], P[0] + np.cumsum(dQ, 0)]), th


def overlap(Q):
    tree = cKDTree(Q[:, :2])
    out = []
    for i in range(len(Q)):
        dd = [np.linalg.norm(Q[i, :2] - Q[j, :2]) for j in tree.query_ball_point(Q[i, :2], 3.0)
              if abs(d[i] - d[j]) > a.revisit_m]
        out.append(min(dd) if dd else np.nan)
    out = np.array(out)
    return out


o0 = overlap(P)
if np.isfinite(o0).sum() < 20 and a.rate is None:
    raise SystemExit("too few revisits (< 20 frames near another lap) to find the drift: give --rate")
if a.rate is None:
    best = None
    for w in np.radians(np.linspace(-a.max_rate, a.max_rate, int(a.max_rate / 0.0025) * 2 + 1)):
        sc = np.nanmean(np.minimum(overlap(corrected(w)[0]), 3.0))
        if best is None or sc < best[1]:
            best = (w, sc)
    w = best[0]
else:
    w = np.radians(a.rate)
Q, th = corrected(w)
o1 = overlap(Q)
print(f"{len(F)} frames, {T[-1] - T[0]:.0f} s, {d[-1]:.0f} m; heading drift {np.degrees(w):+.4f} deg/s "
      f"({np.degrees(w) * (T[-1] - T[0]):+.1f} deg over the run)")
if np.isfinite(o0).any():
    print(f"laps apart (median, frames near another lap): {np.nanmedian(o0):.2f} m -> {np.nanmedian(o1):.2f} m")

os.makedirs(a.out, exist_ok=True)
for sub in ("images", "depth", "masks"):
    src, dst = os.path.join(a.set, sub), os.path.join(a.out, sub)
    if os.path.isdir(src) and not os.path.lexists(dst):
        os.symlink(os.path.relpath(src, a.out), dst)         # relative: works on the host and in containers
C2 = C.copy()
for i in range(len(F)):
    c, s = np.cos(-th[i]), np.sin(-th[i])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    C2[i, :3, :3] = Rz @ C[i, :3, :3]
    C2[i, :3, 3] = Q[i]
    F[i]["transform_matrix"] = C2[i].round(6).tolist()

# starting points from the keyframes' depth (already undistorted, same as bag2splatset), corrected poses
fx, fy, cx, cy = m["fl_x"], m["fl_y"], m["cx"], m["cy"]
GL = np.diag([1.0, -1.0, -1.0, 1.0])
pts, cols = [], []
for i, f in enumerate(F):
    dep = cv2.imread(os.path.join(a.set, f["depth_file_path"]), cv2.IMREAD_UNCHANGED)
    bgr = cv2.imread(os.path.join(a.set, f["file_path"]))
    if dep is None or bgr is None:
        continue
    H, W = dep.shape
    vs, us = np.mgrid[4:H:8, 4:W:8]
    z = dep[vs, us] / 1000.0
    ok = (z > 0.3) & (z < 6.0)
    if "mask_path" in f:
        mk = cv2.imread(os.path.join(a.set, f["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mk is not None:
            ok &= mk[vs, us] > 0
    X = np.stack([(us[ok] - cx) * z[ok] / fx, (vs[ok] - cy) * z[ok] / fy, z[ok], np.ones(ok.sum())])
    Tc = C2[i] @ GL                                         # OpenGL -> OpenCV camera axes
    pts.append((Tc @ X)[:3].T.astype(np.float32))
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
m["frames"] = F
m["ply_file_path"] = "sparse_pc.ply"
m.setdefault("source", {})["heading_drift_deg_per_s"] = round(float(np.degrees(w)), 5)
json.dump(m, open(os.path.join(a.out, "transforms.json"), "w"), indent=1)
print(f"wrote {a.out}: {len(F)} frames, {len(Pp)} starting points")
