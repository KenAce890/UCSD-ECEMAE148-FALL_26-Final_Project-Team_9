"""Find the 2D rigid transform that puts tests/courtyard.npz (track centerline + scenery boxes) into the dataset1
splat's metric world frame, by ICP of the centerline onto the path the real car's camera drove in dataset1.
usage: align_courtyard.py COURTYARD_NPZ DATASET1_TRANSFORMS_JSON OUT_JSON OUT_PNG"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree

npz, tjson, out_json, out_png = sys.argv[1:5]
z = np.load(npz)
C = z["center"]                                   # (N,2) courtyard frame
T = json.load(open(tjson))
P = np.array([np.array(f["transform_matrix"])[:2, 3] for f in T["frames"]])   # camera xy, world frame
# camera sits ahead of base_link; the driven path is ~ the lane middle, good enough for a rigid fit

def fit(A, B):                                    # rigid 2D A->B (Kabsch)
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[1] *= -1; R = (U @ Vt).T
    return R, mb - R @ ma

tree = cKDTree(C)
best = None
for th0 in np.deg2rad(np.arange(0, 360, 10)):    # coarse start angles, both mirror-free
    for flip in (False,):
        R = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])
        t = C.mean(0) - R @ P.mean(0)             # world path -> courtyard frame
        for it in range(60):
            Q = (R @ P.T).T + t
            d, idx = tree.query(Q)
            keep = d < np.percentile(d, 90)
            R2, t2 = fit(P[keep], C[idx[keep]])
            if np.allclose(R2, R) and np.allclose(t2, t, atol=1e-5): break
            R, t = R2, t2
        d, _ = tree.query((R @ P.T).T + t)
        score = np.median(d)
        if best is None or score < best[0]: best = (score, R, t, np.percentile(d, 95))
score, R, t, p95 = best
# invert: courtyard -> world
Rw = R.T; tw = -R.T @ t
yaw = float(np.degrees(np.arctan2(Rw[1, 0], Rw[0, 0])))
Cw = (Rw @ C.T).T + tw
print(f"ICP: driven path to centerline median {score*100:.1f} cm, 95% {p95*100:.1f} cm; courtyard->world yaw {yaw:.1f} deg, "
      f"t ({tw[0]:.2f}, {tw[1]:.2f})")
json.dump({"courtyard_to_world": {"yaw_deg": yaw, "R": Rw.tolist(), "t": tw.tolist()},
           "path_to_centerline_median_m": float(score), "p95_m": float(p95)}, open(out_json, "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 6))
hw = float(z["half_width"])
ax.plot(Cw[:, 0], Cw[:, 1], "g-", lw=1, label="courtyard.npz centerline (aligned)")
for lo, hi in zip(z["box_lo"], z["box_hi"]):
    c = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]], [lo[0], lo[1]]])
    cw = (Rw @ c.T).T + tw; ax.plot(cw[:, 0], cw[:, 1], color="0.6", lw=0.5)
ax.scatter(P[:, 0], P[:, 1], s=0.5, c="b", label="dataset1 camera path")
ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig(out_png, dpi=90)
