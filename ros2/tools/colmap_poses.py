#!/usr/bin/env python3
"""Camera poses for a splat training set from the images themselves (COLMAP / GLOMAP via pycolmap), placed in the
car's metric, z-up frame. Runs on a laptop (CPU); the Nano only trains.

Why: the EKF poses are a flat-ground estimate (fixed height, pitch and roll; heading drifts a little every lap),
so the splat sees one wall from slightly different places and smears it. The reference splats (track2_clean_sh0)
used COLMAP poses. Here the EKF still helps: it picks which far-apart frames show the same place (loop pairs)
and gives the scale and the up direction (COLMAP alone has neither).

  python3 colmap_poses.py <set dir> <work dir> [--prior <transforms.json, drift-corrected>] [--incremental]
  set dir: a bag2splatset set (images/, masks/, depth/, transforms.json - pinhole, already undistorted)
  writes <work dir>/transforms.json + sparse_pc.ply (frames COLMAP placed; others left out) and prints how far
  the COLMAP cameras are from the EKF ones after the best scale/rotation/shift.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("set"); ap.add_argument("work")
ap.add_argument("--prior", default=None, help="transforms.json with (drift-corrected) EKF poses; default: the set's")
ap.add_argument("--incremental", action="store_true", help="incremental mapper instead of global (slower)")
ap.add_argument("--overlap", type=int, default=12, help="sequential neighbors matched")
ap.add_argument("--loop-m", type=float, default=2.5, help="loop pairs: frames this close (EKF) ...")
ap.add_argument("--loop-deg", type=float, default=45.0, help="... facing within this ...")
ap.add_argument("--loop-apart-m", type=float, default=8.0, help="... and this far apart along the path")
ap.add_argument("--loop-per-frame", type=int, default=5)
ap.add_argument("--features", type=int, default=6000)
a = ap.parse_args()
t_start = time.time()
os.makedirs(a.work, exist_ok=True)
m = json.load(open(os.path.join(a.set, "transforms.json")))
prior = json.load(open(a.prior)) if a.prior else m
names = [os.path.basename(f["file_path"]) for f in m["frames"]]
Cp = {os.path.basename(f["file_path"]): np.array(f["transform_matrix"]) for f in prior["frames"]}
img_dir = os.path.abspath(os.path.join(a.set, "images"))
db = os.path.join(a.work, "database.db")

# ---- masks (people) in COLMAP's naming: <image name>.png, black = ignore
mdir = os.path.join(a.work, "masks")
os.makedirs(mdir, exist_ok=True)
for f in m["frames"]:
    if "mask_path" in f:
        src, dst = os.path.abspath(os.path.join(a.set, f["mask_path"])), os.path.join(mdir, os.path.basename(f["file_path"]) + ".png")
        if not os.path.lexists(dst):
            os.symlink(src, dst)

if not os.path.exists(db):
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = f'{m["fl_x"]},{m["fl_y"]},{m["cx"]},{m["cy"]}'
    ro.mask_path = mdir
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = a.features
    eo.sift.peak_threshold = 0.004              # night: low contrast, take weaker corners too
    eo.sift.upright = True                      # the car does not roll
    pycolmap.extract_features(db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=ro, extraction_options=eo)
    print(f"features: {time.time() - t_start:.0f} s", flush=True)

    # ---- pairs: sequential neighbors + loop pairs (same place on another lap, by the EKF)
    so = pycolmap.SequentialPairingOptions()
    so.overlap = a.overlap
    so.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=so)
    print(f"sequential matching: {time.time() - t_start:.0f} s", flush=True)
    P = np.array([Cp[n][:3, 3] if n in Cp else [np.nan] * 3 for n in names])
    fwd = np.array([-Cp[n][:3, 2] if n in Cp else [np.nan] * 3 for n in names])
    dpath = np.r_[0, np.cumsum(np.nan_to_num(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))]
    tree = cKDTree(np.nan_to_num(P[:, :2], nan=1e6))
    pairs = set()
    cosmax = np.cos(np.radians(a.loop_deg))
    for i in range(len(names)):
        cand = [j for j in tree.query_ball_point(P[i, :2], a.loop_m)
                if abs(dpath[i] - dpath[j]) > a.loop_apart_m and fwd[i, :2] @ fwd[j, :2] /
                (np.linalg.norm(fwd[i, :2]) * np.linalg.norm(fwd[j, :2]) + 1e-9) > cosmax]
        cand.sort(key=lambda j: np.linalg.norm(P[i, :2] - P[j, :2]))
        for j in cand[:a.loop_per_frame]:
            pairs.add((min(i, j), max(i, j)))
    pf = os.path.join(a.work, "loop_pairs.txt")
    with open(pf, "w") as fo:
        for i, j in sorted(pairs):
            fo.write(f"{names[i]} {names[j]}\n")
    po = pycolmap.ImportedPairingOptions()
    po.match_list_path = pf
    pycolmap.match_image_pairs(db, pairing_options=po)
    print(f"loop pairs: {len(pairs)} matched, {time.time() - t_start:.0f} s", flush=True)

# ---- mapping
out = os.path.join(a.work, "sparse")
os.makedirs(out, exist_ok=True)
if a.incremental:
    recs = pycolmap.incremental_mapping(db, img_dir, out)
else:
    recs = pycolmap.global_mapping(db, img_dir, out)
rec = max(recs.values(), key=lambda r: r.num_reg_images())
print(f"mapping: {len(recs)} model(s), largest has {rec.num_reg_images()} of {len(names)} images, "
      f"{rec.num_points3D()} points; {time.time() - t_start:.0f} s", flush=True)
rec.write(out)


def cam_from_world(img):
    c = img.cam_from_world
    c = c() if callable(c) else c
    return c.matrix()                                       # 3x4


# ---- into the car's frame: scale + rotation + shift that best puts COLMAP's cameras on the (prior) EKF ones
cw = {}
for img in rec.images.values():
    if img.has_pose if not callable(getattr(img, "has_pose", None)) else img.has_pose():
        M = cam_from_world(img)
        R, t = M[:, :3], M[:, 3]
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = R.T, -R.T @ t
        cw[img.name] = c2w
common = [n for n in names if n in cw and n in Cp]
X = np.array([cw[n][:3, 3] for n in common])
Y = np.array([Cp[n][:3, 3] for n in common])


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / Xc.var(0).sum()
    return s, R, my - s * R @ mx


keep = np.ones(len(X), bool)
for _ in range(4):                                      # drop the worst fits (EKF drift spots) and refit
    s, R, t = umeyama(X[keep], Y[keep])
    res = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1)
    keep = res < max(0.25, np.percentile(res, 80))
print(f"COLMAP -> car frame: scale {s:.3f}; COLMAP cameras vs EKF after the fit: median {np.median(res):.2f} m, "
      f"90% {np.percentile(res, 90):.2f} m (the EKF's own error shows up here too)")
GL = np.diag([1.0, -1.0, -1.0, 1.0])
frames = []
for f in m["frames"]:
    n = os.path.basename(f["file_path"])
    if n not in cw:
        continue
    c2w = cw[n].copy()
    c2w[:3, :3] = R @ c2w[:3, :3]
    c2w[:3, 3] = s * R @ c2w[:3, 3] + t
    g = dict(f)
    for k in ("file_path", "depth_file_path", "mask_path"):
        if k in g:
            g[k] = os.path.relpath(os.path.join(a.set, g[k]), a.work)
    g["transform_matrix"] = (c2w @ GL).round(6).tolist()
    frames.append(g)

# ---- starting points: COLMAP's 3D points + the depth images with the new poses
pts, cols = [], []
xyz = np.array([p.xyz for p in rec.points3D.values()])
if len(xyz):
    pts.append(((s * (R @ xyz.T)).T + t).astype(np.float32))
    cols.append(np.array([p.color for p in rec.points3D.values()], np.uint8))
fx, fy, cx, cy = m["fl_x"], m["fl_y"], m["cx"], m["cy"]
for g in frames:
    dep = cv2.imread(os.path.join(a.work, g["depth_file_path"]), cv2.IMREAD_UNCHANGED) if "depth_file_path" in g else None
    bgr = cv2.imread(os.path.join(a.work, g["file_path"]))
    if dep is None or bgr is None:
        continue
    H, W = dep.shape
    vs, us = np.mgrid[4:H:8, 4:W:8]
    z = dep[vs, us] / 1000.0
    ok = (z > 0.3) & (z < 6.0)
    if "mask_path" in g:
        mk = cv2.imread(os.path.join(a.work, g["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mk is not None:
            ok &= mk[vs, us] > 0
    Xc = np.stack([(us[ok] - cx) * z[ok] / fx, (vs[ok] - cy) * z[ok] / fy, z[ok], np.ones(ok.sum())])
    Tc = np.array(g["transform_matrix"]) @ GL
    pts.append((Tc @ Xc)[:3].T.astype(np.float32))
    cols.append(bgr[vs[ok], us[ok]][:, ::-1])
Pp, Cc = np.concatenate(pts), np.concatenate(cols)
if len(Pp) > 500_000:
    k = np.random.default_rng(0).choice(len(Pp), 500_000, replace=False)
    Pp, Cc = Pp[k], Cc[k]
with open(os.path.join(a.work, "sparse_pc.ply"), "wb") as fo:
    fo.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(Pp)}\nproperty float x\nproperty float y\n"
             f"property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    arr = np.zeros(len(Pp), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr["x"], arr["y"], arr["z"] = Pp.T
    arr["r"], arr["g"], arr["b"] = Cc.T
    fo.write(arr.tobytes())
mo = {k: v for k, v in m.items() if k != "frames"}
mo["ply_file_path"] = "sparse_pc.ply"
mo.setdefault("source", {})
mo["source"] = dict(mo["source"], poses=f"COLMAP ({'incremental' if a.incremental else 'global'}), scaled to the EKF",
                    colmap_scale=round(float(s), 4), ekf_fit_median_m=round(float(np.median(res)), 3))
mo["frames"] = frames
json.dump(mo, open(os.path.join(a.work, "transforms.json"), "w"), indent=1)
print(f"wrote {a.work}/transforms.json: {len(frames)} frames, {len(Pp)} starting points; {time.time() - t_start:.0f} s")
