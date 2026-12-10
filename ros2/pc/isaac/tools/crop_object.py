"""Cut one object out of its walk-around splat, stand it upright on Z=0, scale it to metres, and write a PLY for Isaac Sim.

The object is assumed to sit on a flat support (floor or table) at the point the cameras look at.
  1. object centre  = least-squares point closest to every camera's optical axis
  2. support plane  = RANSAC plane through opaque Gaussians near the centre, normal pointing at the cameras
  3. object         = voxel-connected blob above the plane that contains the centre
  4. frame          = X along the footprint's long axis (PCA), Z up, origin on the support under the footprint centre
  5. scale          = target size (--length along X, or --height along Z) / measured size
Positions, Gaussian scales, rotations and spherical harmonics are all transformed, so view-dependent colour stays correct.

usage: python crop_object.py OBJ_DIR --length 0.483 [--flip] [--yaw DEG] [--out NAME]
       python crop_object.py OBJ_DIR --height 0.229
"""
import argparse, json, os, sys
import numpy as np
from plyfile import PlyData, PlyElement
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("obj_dir")
ap.add_argument("--ply", default=None, help="default OBJ_DIR/export/splat.ply")
ap.add_argument("--length", type=float, help="real size along the long horizontal axis, metres")
ap.add_argument("--height", type=float, help="real height, metres")
ap.add_argument("--flip", action="store_true", help="turn the object 180 deg about Z (swap front/back)")
ap.add_argument("--yaw", type=float, default=0.0, help="extra turn about Z, degrees")
ap.add_argument("--min-h", type=float, default=0.012, help="drop points lower than this x camera distance above the support")
ap.add_argument("--radius", type=float, default=0.8, help="search radius around the centre, x camera distance")
ap.add_argument("--out", default="object_metric")
ap.add_argument("--max-tilt", type=float, default=35.0, help="support plane normal within this many deg of the cameras' mean up")
ap.add_argument("--up", default="camera", choices=["camera", "above"], help="floor normal prior: cameras' up axis, or object->cameras")
ap.add_argument("--drop-flat", type=float, default=0.0, help="drop footprint cells lower than this x object height (mats, paper)")
a = ap.parse_args()
if (a.length is None) == (a.height is None):
    sys.exit("give exactly one of --length or --height")

D = a.obj_dir
ply = PlyData.read(a.ply or os.path.join(D, "export", "splat.ply"))
v = ply["vertex"].data
names = v.dtype.names
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
opa = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
lsc = np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)
print(f"loaded {len(P):,} Gaussians")

# ---- cameras (nerfstudio OpenGL c2w; with orientation/center none + no auto-scale this is the PLY frame)
T = json.load(open(os.path.join(D, "transforms.json")))
C2W = np.array([f["transform_matrix"] for f in T["frames"]], dtype=np.float64)
cam_o = C2W[:, :3, 3]
cam_f = -C2W[:, :3, 2]                      # OpenGL looks down -Z
cam_f /= np.linalg.norm(cam_f, axis=1, keepdims=True)

# 1. centre: argmin sum |(I - f f^T)(x - o)|^2
A = np.zeros((3, 3)); b = np.zeros(3)
for o, f in zip(cam_o, cam_f):
    M = np.eye(3) - np.outer(f, f); A += M; b += M @ o
centre = np.linalg.solve(A, b)
dcam = np.median(np.linalg.norm(cam_o - centre, axis=1))
print(f"{len(cam_o)} cameras, median distance to centre {dcam:.3f} units")

# 2. support plane by RANSAC
good = (opa > 0.5) & (np.linalg.norm(P - centre, axis=1) < 1.5 * dcam) & (lsc.max(1) < np.log(0.05 * dcam))
Q = P[good]
rng = np.random.default_rng(0)
tol = 0.004 * dcam
best = (0, None, None)
if a.up == "above":   # rotated / sideways video: the cameras are above the floor, around the object
    cam_up = (cam_o - centre).mean(0)
else:                 # phone held upright: the floor normal is near the cameras' mean up axis
    cam_up = C2W[:, :3, 1].mean(0)
cam_up /= np.linalg.norm(cam_up)
for _ in range(3000):
    s = Q[rng.choice(len(Q), 3, replace=False)]
    n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
    if nn < 1e-12: continue
    n /= nn
    if abs(n @ cam_up) < np.cos(np.radians(a.max_tilt)): continue   # walls / benches / the object's own sides
    cnt = int((np.abs((Q - s[0]) @ n) < tol).sum())
    if cnt > best[0]: best = (cnt, n, s[0])
_, n, p0 = best
inl = Q[np.abs((Q - p0) @ n) < tol]          # refine with SVD on the inliers
p0 = inl.mean(0); n = np.linalg.svd(inl - p0, full_matrices=False)[2][2]
if np.median((cam_o - p0) @ n) < 0: n = -n    # normal toward the cameras
print(f"support plane tilt vs camera up: {np.degrees(np.arccos(min(1, abs(n @ cam_up)))):.1f} deg")
print(f"support plane: {len(inl):,} inliers of {len(Q):,} ({100*len(inl)/len(Q):.0f}%)")
centre = centre - ((centre - p0) @ n) * n       # drop the centre onto the plane

# plane basis
e1 = np.cross(n, [1, 0, 0]);  e1 = e1 if np.linalg.norm(e1) > 0.1 else np.cross(n, [0, 1, 0])
e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
h = (P - centre) @ n
uv = np.stack([(P - centre) @ e1, (P - centre) @ e2], 1)

# 3. blob above the plane that holds the centre
cand = (h > a.min_h * dcam) & (h < 1.5 * dcam) & (np.linalg.norm(uv, axis=1) < a.radius * dcam) & (opa > 0.1)
vox = 0.01 * dcam
L = np.stack([uv[:, 0], uv[:, 1], h], 1)
lo = L[cand].min(0)
ijk = np.floor((L - lo) / vox).astype(int)
shape = ijk[cand].max(0) + 1
grid = np.zeros(shape, bool); grid[tuple(ijk[cand].T)] = True
grid = ndimage.binary_closing(grid, iterations=1)
lab, nlab = ndimage.label(grid, structure=np.ones((3, 3, 3)))
sizes = ndimage.sum(np.ones_like(lab), lab, range(1, nlab + 1))
# component closest to the centre column (weight by size so a stray floater near the centre does not win)
cl = [(np.linalg.norm(np.argwhere(lab == k + 1)[:, :2].mean(0) * vox + lo[:2]) / (sizes[k] ** 0.33), k + 1)
      for k in np.argsort(-sizes)[:20]]
for k in np.argsort(-sizes)[:8]:
    print(f"  component {k + 1}: {int(sizes[k])} voxels, centre {np.argwhere(lab == k + 1)[:, :2].mean(0) * vox + lo[:2]} "
          f"(dcam units {dcam:.3f})")
# drop specks: a component must hold at least 5% of the largest one near the centre column
big = [(d, k) for d, k in cl if sizes[k - 1] >= 0.05 * max(sizes[j - 1] for _, j in cl)]
keep_lab = min(big)[1]
inside = np.zeros(len(P), bool)
ok = cand & np.all((ijk >= 0) & (ijk < shape), 1)
inside[ok] = lab[tuple(ijk[ok].T)] == keep_lab
print(f"object blob: {inside.sum():,} Gaussians (component {keep_lab} of {nlab}, {int(sizes[keep_lab-1])} voxels)")
if a.drop_flat > 0:   # mats / paper / floor fuzz joined to the object: footprint cells that never rise above drop_flat x height
    hmax = np.percentile(h[inside], 99.5)
    cell = np.floor(uv[inside] / (2 * vox)).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    uk, inv = np.unique(key, return_inverse=True)
    top = np.full(len(uk), -np.inf); np.maximum.at(top, inv, h[inside])
    keep = top[inv] > a.drop_flat * hmax
    idx = np.flatnonzero(inside); inside[idx[~keep]] = False
    print(f"dropped {int((~keep).sum()):,} Gaussians in flat parts (< {a.drop_flat:.2f} x height)")

# 4. object frame: PCA of the footprint (opacity weighted)
w = opa[inside]
U = uv[inside]; c2 = (U * w[:, None]).sum(0) / w.sum()
cov = np.cov((U - c2).T, aweights=w)
evals, evecs = np.linalg.eigh(cov)
ax = evecs[:, 1]                                  # long axis in plane coords
# PCA can sit diagonally on box-like objects (chairs): take the yaw (within 90 deg) with the smallest footprint
best_a = None
for d in np.radians(np.arange(-45, 45, 1.0)):
    c_, s_ = np.cos(d), np.sin(d); axd = np.array([c_ * ax[0] - s_ * ax[1], s_ * ax[0] + c_ * ax[1]])
    pl = (U - c2) @ axd; pw = (U - c2) @ np.array([-axd[1], axd[0]])
    area = np.ptp(np.percentile(pl, [0.5, 99.5])) * np.ptp(np.percentile(pw, [0.5, 99.5]))
    if best_a is None or area < best_a[0]: best_a = (area, axd)
ax = best_a[1]
if np.ptp(np.percentile((U - c2) @ np.array([-ax[1], ax[0]]), [0.5, 99.5])) > np.ptp(np.percentile((U - c2) @ ax, [0.5, 99.5])):
    ax = np.array([-ax[1], ax[0]])                # keep X along the longer side
lat = np.array([-ax[1], ax[0]])
Ul = (U - c2) @ ax; Uw = (U - c2) @ lat
lo_l, hi_l = np.percentile(Ul, [0.5, 99.5]); lo_w, hi_w = np.percentile(Uw, [0.5, 99.5])
mid = c2 + ax * (lo_l + hi_l) / 2 + lat * (lo_w + hi_w) / 2
length_u, width_u = hi_l - lo_l, hi_w - lo_w
height_u = np.percentile(h[inside], 99.5)
print(f"measured (units): length {length_u:.4f}  width {width_u:.4f}  height {height_u:.4f}")

X = ax[0] * e1 + ax[1] * e2
Y = np.cross(n, X)
R = np.stack([X, Y, n])                           # rows: object axes in the PLY frame
yaw = np.deg2rad(a.yaw + (180 if a.flip else 0))
Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
R = Rz @ R
origin = centre + mid[0] * e1 + mid[1] * e2

# 5. scale
s = a.length / length_u if a.length else a.height / height_u
print(f"scale {s:.5f} m/unit -> length {length_u*s:.3f} m, width {width_u*s:.3f} m, height {height_u*s:.3f} m")

# ---- write the transformed, cropped PLY
sel = inside & (opa > 0.02)
out = np.empty(sel.sum(), dtype=v.dtype)
for k in names: out[k] = v[k][sel]
Pn = s * (P[sel] - origin) @ R.T
out["x"], out["y"], out["z"] = Pn.T.astype(np.float32)
for i in range(3): out[f"scale_{i}"] = (lsc[sel, i] + np.log(s)).astype(np.float32)
if "nx" in names:
    for k in ("nx", "ny", "nz"): out[k] = 0

def quat_of(Rm):
    w = np.sqrt(max(0, 1 + Rm[0, 0] + Rm[1, 1] + Rm[2, 2])) / 2
    x = np.sqrt(max(0, 1 + Rm[0, 0] - Rm[1, 1] - Rm[2, 2])) / 2
    y = np.sqrt(max(0, 1 - Rm[0, 0] + Rm[1, 1] - Rm[2, 2])) / 2
    z = np.sqrt(max(0, 1 - Rm[0, 0] - Rm[1, 1] + Rm[2, 2])) / 2
    x = np.copysign(x, Rm[2, 1] - Rm[1, 2]); y = np.copysign(y, Rm[0, 2] - Rm[2, 0]); z = np.copysign(z, Rm[1, 0] - Rm[0, 1])
    return np.array([w, x, y, z])

def qmul(q, r):  # q * r, q is (4,), r is (N,4) wxyz
    w0, x0, y0, z0 = q; w1, x1, y1, z1 = r.T
    return np.stack([w0*w1 - x0*x1 - y0*y1 - z0*z1, w0*x1 + x0*w1 + y0*z1 - z0*y1,
                     w0*y1 - x0*z1 + y0*w1 + z0*x1, w0*z1 + x0*y1 - y0*x1 + z0*w1], 1)

qR = quat_of(R)
qr = np.stack([v[f"rot_{i}"][sel] for i in range(4)], 1).astype(np.float64)
qr /= np.linalg.norm(qr, axis=1, keepdims=True)
qn = qmul(qR, qr)
for i in range(4): out[f"rot_{i}"] = qn[:, i].astype(np.float32)

# spherical harmonics (3DGS real basis, degree <= 3): fit each band's rotation matrix from sample directions
def sh_basis(d):
    x, y, z = d.T
    return [np.stack([-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x], 1),
            np.stack([1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (2 * z * z - x * x - y * y),
                      -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y)], 1),
            np.stack([-0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z,
                      -0.4570457994644658 * y * (4 * z * z - x * x - y * y), 0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
                      -0.4570457994644658 * x * (4 * z * z - x * x - y * y), 1.445305721320277 * z * (x * x - y * y),
                      -0.5900435899266435 * x * (x * x - 3 * y * y)], 1)]
rest = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
if rest:
    ncoef = len(rest) // 3; deg = int(round(np.sqrt(ncoef + 1))) - 1
    F = np.stack([v[k][sel] for k in rest], 1).astype(np.float64).reshape(-1, 3, ncoef)  # channel-major
    d = rng.normal(size=(4000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    Y0, Y1 = sh_basis(d), sh_basis(d @ R)         # Y(d) and Y(R^T d)
    start = 0
    for l in range(deg):
        m = 2 * l + 3
        At = np.linalg.lstsq(Y0[l], Y1[l], rcond=None)[0]   # Y(R^T d) = Y(d) A^T
        F[:, :, start:start + m] = F[:, :, start:start + m] @ At.T
        start += m
    F = F.reshape(len(F), -1)
    for i, k in enumerate(rest): out[k] = F[:, i].astype(np.float32)
    print(f"rotated SH degree {deg}")

os.makedirs(os.path.join(D, "metric"), exist_ok=True)
op = os.path.join(D, "metric", a.out + ".ply")
PlyData([PlyElement.describe(out, "vertex")], text=False).write(op)
lo3 = np.percentile(Pn, 0.5, axis=0); hi3 = np.percentile(Pn, 99.5, axis=0); lo3[2] = 0.0
meta = dict(ply=op, gaussians=int(sel.sum()), scale_m_per_unit=s, bbox_min=lo3.tolist(), bbox_max=hi3.tolist(),
            measured_units=dict(length=length_u, width=width_u, height=height_u),
            metric=dict(length=length_u * s, width=width_u * s, height=height_u * s),
            R=R.tolist(), origin=origin.tolist())
json.dump(meta, open(os.path.join(D, "metric", a.out + ".json"), "w"), indent=1)
print(f"wrote {op}: {sel.sum():,} Gaussians, bbox {np.round(lo3,3)} .. {np.round(hi3,3)}")

# ---- quick orthographic previews (top / side / front), DC colour, opacity sorted
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rgb = np.clip(0.5 + 0.28209479177387814 * np.stack([out["f_dc_0"], out["f_dc_1"], out["f_dc_2"]], 1), 0, 1)
o = 1 / (1 + np.exp(-out["opacity"].astype(np.float64)))
fig, axs = plt.subplots(1, 3, figsize=(18, 6))
for axp, (i, j, t) in zip(axs, [(0, 1, "top (X right = forward, Y up)"), (0, 2, "side (X forward, Z up)"), (1, 2, "front (Y, Z up)")]):
    order = np.argsort(Pn[:, 3 - i - j]) if t.startswith("top") else np.argsort(-Pn[:, 3 - i - j] * (1 if i == 0 else -1))
    axp.scatter(Pn[order, i], Pn[order, j], c=rgb[order], s=0.3, alpha=np.clip(o[order], 0.05, 1))
    axp.set_aspect("equal"); axp.set_title(t); axp.grid(alpha=0.3)
plt.tight_layout(); pp = os.path.join(D, "metric", a.out + "_views.png"); plt.savefig(pp, dpi=90)
print("preview", pp)
