#!/usr/bin/env python3
"""How wrong are the car's EKF camera poses? Measured against COLMAP poses of the same frames (colmap_poses.py
output: already scaled/rotated into the car's frame), split into the causes we can fix on the car:
  heading     EKF yaw - COLMAP yaw over time: a steady slope = gyro bias (drift); jumps = slips/bumps
  timing      heading error that follows the turn rate = the image and the pose are stamped apart (dt = slope)
  tilt        COLMAP pitch/roll per frame: the EKF keeps them fixed (flat ground); bumps/slopes show up here
  height      COLMAP camera height per frame: the EKF keeps it fixed
  position    after removing all of the above
  python3 pose_error_vs_colmap.py <ekf transforms.json> <colmap transforms.json> [plot.png]
"""
import json
import os
import sys

import numpy as np

ekf = {os.path.basename(f["file_path"]): f for f in json.load(open(sys.argv[1]))["frames"]}
col = {os.path.basename(f["file_path"]): f for f in json.load(open(sys.argv[2]))["frames"]}
names = sorted(n for n in col if n in ekf)
T = np.array([ekf[n]["time"] for n in names])
GL = np.diag([1.0, -1.0, -1.0, 1.0])
E = np.array([np.array(ekf[n]["transform_matrix"]) @ GL for n in names])    # OpenCV camera-to-world
C = np.array([np.array(col[n]["transform_matrix"]) @ GL for n in names])
# camera axes: z forward, y down. yaw = heading of the forward axis; pitch = forward axis up/down; roll from y axis
def angles(M):
    f, dn = M[:, :3, 2], M[:, :3, 1]
    yaw = np.arctan2(f[:, 1], f[:, 0])
    pitch = np.arcsin(np.clip(f[:, 2], -1, 1))
    left = np.cross(np.array([0, 0, 1.0]), f)
    left /= np.linalg.norm(left, axis=1, keepdims=True) + 1e-12
    roll = np.arcsin(np.clip(np.einsum("ij,ij->i", -dn, left), -1, 1))
    return yaw, pitch, roll
ye, pe, re_ = angles(E)
yc, pc, rc = angles(C)
dyaw = np.degrees(np.unwrap(ye - yc))
dyaw -= np.median(dyaw)
# turn rate (COLMAP), deg/s
rate = np.gradient(np.degrees(np.unwrap(yc)), T)
A = np.stack([T - T.mean(), rate, np.ones_like(T)], 1)
ok = np.abs(rate) < 200
coef, *_ = np.linalg.lstsq(A[ok], dyaw[ok], rcond=None)
resid = dyaw - A @ coef
print(f"{len(names)} frames compared, {T[-1] - T[0]:.0f} s")
print(f"heading (EKF - COLMAP): spread {np.std(dyaw):.2f} deg; steady drift {coef[0]:+.4f} deg/s "
      f"({coef[0] * (T[-1] - T[0]):+.1f} deg over the run); left after drift+timing: {np.std(resid):.2f} deg (std)")
print(f"timing: heading error per deg/s of turning {coef[1]:+.4f} s  -> pose and image ~{abs(coef[1]) * 1000:.0f} ms apart "
      f"({'pose late' if coef[1] > 0 else 'pose early'})")
print(f"tilt the EKF leaves out: pitch {np.degrees(pc).std():.2f} deg std (range {np.degrees(np.ptp(pc)):.1f}), "
      f"roll {np.degrees(rc).std():.2f} deg std (range {np.degrees(np.ptp(rc)):.1f}); EKF pitch fixed at "
      f"{np.degrees(np.median(pe)):.1f}, COLMAP median {np.degrees(np.median(pc)):.1f}")
dpitch, droll = np.degrees(pe - pc), np.degrees(re_ - rc)
print(f"tilt error (EKF set - COLMAP): pitch {dpitch.std():.2f} deg std, offset {np.median(dpitch):+.2f}; "
      f"roll {droll.std():.2f} deg std, offset {np.median(droll):+.2f}")
print(f"camera height: COLMAP {C[:, 2, 3].std() * 100:.1f} cm std (range {np.ptp(C[:, 2, 3]) * 100:.0f} cm); EKF fixed")
dp = np.linalg.norm(E[:, :2, 3] - C[:, :2, 3], axis=1)
print(f"position (x,y) EKF vs COLMAP: median {np.median(dp):.2f} m, 90% {np.percentile(dp, 90):.2f} m")
if len(sys.argv) > 3:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    ax[0].plot(T, dyaw, lw=0.8, label="EKF - COLMAP"); ax[0].plot(T, A @ coef, lw=0.8, label="drift + timing fit")
    ax[0].set_ylabel("heading error (deg)"); ax[0].legend()
    ax[1].plot(T, np.degrees(pc), lw=0.8, label="COLMAP pitch"); ax[1].plot(T, np.degrees(rc), lw=0.8, label="COLMAP roll")
    ax[1].plot(T, np.degrees(pe), lw=0.8, label="EKF pitch"); ax[1].set_ylabel("deg"); ax[1].legend()
    ax[2].plot(T, C[:, 2, 3] * 100, lw=0.8, label="COLMAP"); ax[2].plot(T, E[:, 2, 3] * 100, lw=0.8, label="EKF")
    ax[2].set_ylabel("camera height (cm)"); ax[2].legend()
    ax[3].plot(T, dp, lw=0.8); ax[3].set_ylabel("x,y error (m)"); ax[3].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(sys.argv[3], dpi=90)
