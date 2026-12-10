"""Ground under the car from the car's own recorded camera poses (dataset1 transforms.json, the splat's metric frame).
The OAK sits cam_z above the floor at cam_x ahead of the rear axle, pitched cam_pitch down. For each frame the rear
axle on the floor = camera - cam_x * car forward - cam_z * car up. Prints how far the floor departs from the sim's flat
z = 0; with --out writes a grid of local ground planes z = a x + b y + c (fitted to the rear-axle points within
--radius, Gaussian weights) that robocar_isaac.py follows (--terrain): the car's height, pitch and roll on the scan."""
import argparse, json, math
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--transforms", default="/mnt/c/Users/cngam/dataset1_splat_model/transforms.json")
ap.add_argument("--cam-z", type=float, default=0.237); ap.add_argument("--cam-x", type=float, default=0.292)
ap.add_argument("--cam-pitch", type=float, default=0.044)
ap.add_argument("--cell", type=float, default=0.10); ap.add_argument("--radius", type=float, default=0.6)
ap.add_argument("--sigma", type=float, default=0.3); ap.add_argument("--min-poses", type=int, default=8)
ap.add_argument("--out", default="")
a = ap.parse_args()

tj = json.load(open(a.transforms))
C = np.array([f["transform_matrix"] for f in tj["frames"]], float)[:, :3, :]
pos = C[:, :, 3]
fwd_cam = -C[:, :, 2]; up_cam = C[:, :, 1]                 # nerfstudio / OpenGL: camera looks down -Z, +Y up
right = np.cross(fwd_cam, up_cam)
cp, sp = math.cos(a.cam_pitch), math.sin(a.cam_pitch)      # undo the mount pitch (about the car's right axis)
fwd = fwd_cam * cp + up_cam * sp; up = up_cam * cp - fwd_cam * sp
pitch = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))    # + nose up
roll = np.degrees(np.arcsin(np.clip(-right[:, 2] / np.linalg.norm(right, axis=1), -1, 1)))
base = pos - fwd * a.cam_x - up * a.cam_z                    # rear axle on the floor
print(f"{len(pos)} poses")
print(f"camera z      : p5 {np.percentile(pos[:, 2], 5):+.3f}  p50 {np.median(pos[:, 2]):+.3f}  p95 {np.percentile(pos[:, 2], 95):+.3f} m  (flat sim: {a.cam_z:+.3f})")
print(f"ground z      : p5 {np.percentile(base[:, 2], 5):+.3f}  p50 {np.median(base[:, 2]):+.3f}  p95 {np.percentile(base[:, 2], 95):+.3f} m  (flat sim: 0)")
print(f"car pitch deg : p5 {np.percentile(pitch, 5):+.2f}  p50 {np.median(pitch):+.2f}  p95 {np.percentile(pitch, 95):+.2f}")
print(f"car roll deg  : p5 {np.percentile(roll, 5):+.2f}  p50 {np.median(roll):+.2f}  p95 {np.percentile(roll, 95):+.2f}")
if not a.out:
    raise SystemExit

lo = base[:, :2].min(0) - 1.0; hi = base[:, :2].max(0) + 1.0
nx, ny = (np.ceil((hi - lo) / a.cell)).astype(int) + 1
gx = lo[0] + np.arange(nx) * a.cell; gy = lo[1] + np.arange(ny) * a.cell
abc = np.full((ny, nx, 3), np.nan)
P = base
for j, y in enumerate(gy):
    dy = P[:, 1] - y
    rows = np.abs(dy) < a.radius
    if rows.sum() < a.min_poses: continue
    Pr = P[rows]
    for i, x in enumerate(gx):
        d2 = (Pr[:, 0] - x) ** 2 + (Pr[:, 1] - y) ** 2
        sel = d2 < a.radius ** 2
        if sel.sum() < a.min_poses: continue
        q = Pr[sel]; w = np.sqrt(np.exp(-d2[sel] / (2 * a.sigma ** 2)))
        A = np.c_[q[:, 0] - x, q[:, 1] - y, np.ones(len(q))] * w[:, None]
        sol, *_ = np.linalg.lstsq(A, q[:, 2] * w, rcond=None)
        sol[:2] = np.clip(sol[:2], -0.1, 0.1)               # never steeper than ~6 deg
        abc[j, i] = sol                                      # local plane about the cell centre: z = c + a dx + b dy
valid = np.isfinite(abc[..., 2])
# fill cells away from the driven path with the nearest valid cell (flat there: the car never drives far off it)
vj, vi = np.nonzero(valid)
jj, ii = np.nonzero(~valid)
for k0 in range(0, len(jj), 4096):
    j1, i1 = jj[k0:k0 + 4096], ii[k0:k0 + 4096]
    near = np.argmin((j1[:, None] - vj[None]) ** 2 + (i1[:, None] - vi[None]) ** 2, 1)
    abc[j1, i1] = abc[vj[near], vi[near]] * np.array([0.0, 0.0, 1.0])
np.savez_compressed(a.out, origin=lo, cell=a.cell, abc=abc.astype(np.float32), valid=valid,
                    source=a.transforms, cam_z=a.cam_z, cam_x=a.cam_x, cam_pitch=a.cam_pitch)
sl = np.degrees(np.arctan(np.hypot(abc[valid][:, 0], abc[valid][:, 1])))
print(f"grid {nx}x{ny} cells of {a.cell} m, {valid.sum()} fitted; slope deg p50 {np.median(sl):.2f} p95 {np.percentile(sl, 95):.2f}; wrote {a.out}")
