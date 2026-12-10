"""Metric-scale + floor-align a COLMAP model using OAK-D depth maps, and write a nerfstudio dataset.
World frame out: meters, +z up, floor at z=0, origin under the centroid of the driven path.
usage: align.py TRACK_DIR RAW_DIR SPARSE_MODEL_DIR"""
import json, sys, os
import numpy as np, cv2
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary, read_images_binary, read_points3D_binary, qvec2rotmat

T, RAW, M = sys.argv[1:4]
ph = json.load(open(f"{T}/pinhole.json"))
cams, imgs, pts = read_cameras_binary(f"{M}/cameras.bin"), read_images_binary(f"{M}/images.bin"), read_points3D_binary(f"{M}/points3D.bin")
print(f"model: {len(imgs)} images, {len(pts)} points")
Kp = np.array([[ph["fl_x"], 0, ph["cx"]], [0, ph["fl_y"], ph["cy"]], [0, 0, 1]])
K0, D0 = np.array(ph["orig_K"]), np.array(ph["orig_D"])
P = {pid: p.xyz for pid, p in pts.items()}

# ---------- 1. metric scale from depth ----------
hyp = {"pinhole": [], "distorted": []}
for k, im in sorted(imgs.items())[::3]:
    d = cv2.imread(f"{RAW}/depth/{os.path.splitext(im.name)[0]}.png", -1)
    if d is None: continue
    dh, dw = d.shape; sx, sy = dw / ph["w"], dh / ph["h"]
    R, t = qvec2rotmat(im.qvec), im.tvec
    ids = [i for i in im.point3D_ids if i != -1]
    if len(ids) < 20: continue
    Xc = (R @ np.array([P[i] for i in ids]).T).T + t
    Xc = Xc[Xc[:, 2] > 1e-6]
    uv_p = (Kp @ (Xc / Xc[:, 2:3]).T).T[:, :2]
    uv_d = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K0, D0)[0].reshape(-1, 2)
    for name, uv in (("pinhole", uv_p), ("distorted", uv_d)):
        u, v = (uv[:, 0] * sx).astype(int), (uv[:, 1] * sy).astype(int)
        ok = (u >= 0) & (u < dw) & (v >= 0) & (v < dh)
        dz = d[v[ok], u[ok]].astype(np.float64) / 1000.0
        good = (dz > 0.2) & (dz < 8)
        hyp[name] += list(dz[good] / Xc[ok][good, 2])
for name, r in hyp.items():
    r = np.array(r); med = np.median(r); mad = np.median(np.abs(r - med)) / med
    print(f"  depth/colmap ratio [{name:9s}] n={len(r)} median={med:.4f} rel.MAD={mad:.3f}")
best = min(hyp, key=lambda n: np.median(np.abs(np.array(hyp[n]) - np.median(hyp[n]))) / np.median(hyp[n]))
r = np.array(hyp[best]); s = float(np.median(r))
rel_mad = float(np.median(np.abs(r - s)) / s)
print(f"-> depth is aligned to the {best} image; scale = {s:.4f} m per COLMAP unit (rel.MAD {rel_mad:.3f})")

# ---------- 2. camera poses (metric) ----------
names, c2w = [], []
for k, im in sorted(imgs.items(), key=lambda kv: kv[1].name):
    R, t = qvec2rotmat(im.qvec), im.tvec
    m = np.eye(4); m[:3, :3] = R.T; m[:3, 3] = -R.T @ t * s
    names.append(im.name); c2w.append(m)
c2w = np.array(c2w); C = c2w[:, :3, 3]

# ---------- 3. up = normal of the plane the camera drives in ----------
mu = C.mean(0); U, S, Vt = np.linalg.svd(C - mu)
n = Vt[2]
cam_up = -c2w[:, :3, 1].mean(0)  # COLMAP/OpenCV camera y points down
if n @ cam_up < 0: n = -n
planar_rms = float(np.sqrt(np.mean(((C - mu) @ n) ** 2)))
tilt = float(np.degrees(np.arccos(np.clip((cam_up / np.linalg.norm(cam_up)) @ n, -1, 1))))
print(f"camera path: extent {S[0]/np.sqrt(len(C)):.2f}/{S[1]/np.sqrt(len(C)):.2f} m (rms), off-plane rms {planar_rms*100:.1f} cm; mean camera tilt vs up {tilt:.1f} deg")

# ---------- 4. floor height from sparse points below the camera plane ----------
X = np.array([p.xyz for p in pts.values()]) * s
rgb = np.array([p.rgb for p in pts.values()])
err = np.array([p.error for p in pts.values()])
h = (X - mu) @ n
below = h[(h < -0.03) & (h > -1.0)]
hist, edges = np.histogram(below, bins=200)
floor_h = float(edges[np.argmax(hist)] + (edges[1] - edges[0]) / 2)
print(f"camera height above floor: {-floor_h*100:.1f} cm (from {len(below)} points)")

# ---------- 5. build world frame ----------
x_ax = Vt[0] - (Vt[0] @ n) * n; x_ax /= np.linalg.norm(x_ax)
y_ax = np.cross(n, x_ax)
Rw = np.stack([x_ax, y_ax, n])                # rows: new axes in old coords
origin = mu + floor_h * n
A = np.eye(4); A[:3, :3] = Rw; A[:3, 3] = -Rw @ origin   # metric-COLMAP -> world
c2w_w = A @ c2w
c2w_gl = c2w_w @ np.diag([1, -1, -1, 1])       # OpenCV -> OpenGL camera axes (nerfstudio)
Xw = (Rw @ (X - origin).T).T
keep = err < 2.0
print(f"world: cameras z = {c2w_w[:, 2, 3].mean()*100:.1f} +- {c2w_w[:, 2, 3].std()*100:.1f} cm; "
      f"floor points |z|<2cm: {(np.abs(Xw[:, 2]) < 0.02).mean()*100:.0f}% of points; xy span "
      f"{np.ptp(c2w_w[:, 0, 3]):.2f} x {np.ptp(c2w_w[:, 1, 3]):.2f} m")

# ---------- 6. write nerfstudio dataset ----------
with open(f"{T}/sparse_pc.ply", "w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {keep.sum()}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p, c in zip(Xw[keep], rgb[keep]): f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")
frames = [{"file_path": f"images/{nm}", "mask_path": f"masks/{os.path.splitext(nm)[0]}.png",
           "transform_matrix": m.tolist()} for nm, m in zip(names, c2w_gl)]
json.dump({"camera_model": "PINHOLE", "w": ph["w"], "h": ph["h"], "fl_x": ph["fl_x"], "fl_y": ph["fl_y"],
           "cx": ph["cx"], "cy": ph["cy"], "ply_file_path": "sparse_pc.ply", "frames": frames},
          open(f"{T}/transforms.json", "w"), indent=1)
json.dump({"units": "meters", "up": "+z", "floor_z": 0.0, "scale_m_per_colmap_unit": s, "depth_alignment": best,
           "depth_scale_rel_mad": rel_mad, "camera_height_m": -floor_h, "path_off_plane_rms_m": planar_rms,
           "colmap_to_world_after_scale": A.tolist(), "n_registered": len(names), "n_points": int(keep.sum())},
          open(f"{T}/world_frame.json", "w"), indent=1)
print(f"wrote {T}/transforms.json ({len(frames)} frames), sparse_pc.ply, world_frame.json")
