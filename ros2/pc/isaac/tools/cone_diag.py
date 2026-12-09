"""Where are the strongly coloured Gaussians of a cone splat vs. the camera-axis centre?  usage: cone_diag.py OBJ_DIR [red|yellow|blue]"""
import json, os, sys
import numpy as np
from plyfile import PlyData

D, col = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "red")
v = PlyData.read(os.path.join(D, "export", "splat.ply"))["vertex"].data
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
opa = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
rgb = np.clip(0.5 + 0.28209479 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
r, g, b = rgb.T
sel = {"red": (r > 0.45) & (r > 2.0 * g) & (r > 2.0 * b),
       "yellow": (r > 0.5) & (g > 0.4) & (b < 0.5 * g),
       "blue": (b > 0.35) & (b > 1.6 * r) & (b > 1.2 * g)}[col] & (opa > 0.5)
T = json.load(open(os.path.join(D, "transforms.json")))
C2W = np.array([f["transform_matrix"] for f in T["frames"]]); o = C2W[:, :3, 3]; f = -C2W[:, :3, 2]
A = np.zeros((3, 3)); bb = np.zeros(3)
for oo, ff in zip(o, f):
    M = np.eye(3) - np.outer(ff, ff); A += M; bb += M @ oo
c = np.linalg.solve(A, bb)
print("cameras", len(o), "centre", c.round(3), "median cam dist", np.median(np.linalg.norm(o - c, axis=1)).round(3))
Q = P[sel]
print(f"{col} Gaussians: {sel.sum():,}")
if len(Q):
    med = np.median(Q, 0)
    d = np.linalg.norm(Q - med, axis=1); core = Q[d < np.percentile(d, 80)]
    print("median", med.round(3), "dist to centre", np.linalg.norm(med - c).round(3),
          "core extent", np.ptp(core, 0).round(3), "cam dist to cone", np.median(np.linalg.norm(o - med, axis=1)).round(3))
    # where do the cameras look relative to the cone: angle between axis and direction to cone
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", f, (med - o) / np.linalg.norm(med - o, axis=1)[:, None]), -1, 1)))
    print("angle camera axis -> cone: median", np.median(ang).round(1), "deg, 90th pct", np.percentile(ang, 90).round(1))
