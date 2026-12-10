"""Remove splat Gaussians from the space the real car's body swept while recording dataset1.

The real car drove through that space, so nothing solid can be there. What the splat puts there are floaters:
faint Gaussians hanging along the recording camera's path. The sim's stereo depth saw them as obstacles in
the lane (probe13, 2026-12-08: points ~0.2 m up across the lane at s = 15.5; the car stopped there for good).
usage (WSL python3 with numpy + scipy):
  filter_swept.py IN.ply OUT.ply [transforms.json]
Car body in base_link (robot.yaml: 0.483 m long, bumper 0.419 m ahead of base_link, 0.279 m wide) + margin,
from 4 cm above the ground (the floor and the paint stay) to 0.34 m (above the OAK on its mount)."""
import json, math, sys
import numpy as np
from scipy.spatial import cKDTree

src, dst = sys.argv[1], sys.argv[2]
tj = sys.argv[3] if len(sys.argv) > 3 else "/mnt/c/Users/cngam/dataset1_splat_model/transforms.json"
X0, X1, HALF_W, Z0, Z1 = -0.064 - 0.03, 0.419 + 0.03, 0.279 / 2 + 0.03, 0.04, 0.34
CAM_X, CAM_Z = 0.292, 0.237

raw = open(src, "rb").read()
end = raw.index(b"end_header\n") + len(b"end_header\n")
head = raw[:end].decode()
props = [l.split()[-1] for l in head.splitlines() if l.startswith("property")]
n = int(next(l for l in head.splitlines() if l.startswith("element vertex")).split()[-1])
assert all(l.split()[1] == "float" for l in head.splitlines() if l.startswith("property")), "only float properties"
data = np.frombuffer(raw[end:end + n * 4 * len(props)], np.float32).reshape(n, len(props))
xyz = data[:, :3].astype(np.float64)

poses = []
for f in json.load(open(tj))["frames"]:
    M = np.array(f["transform_matrix"]); fwd = -M[:3, 2]; yaw = math.atan2(fwd[1], fwd[0])
    poses.append((M[0, 3] - CAM_X * math.cos(yaw), M[1, 3] - CAM_X * math.sin(yaw), M[2, 3] - CAM_Z, yaw))
poses = np.array(poses)
tree = cKDTree(poses[:, :2])
inside = np.zeros(n, bool)
cand = np.nonzero((xyz[:, 2] > poses[:, 2].min() + Z0 - 0.05) & (xyz[:, 2] < poses[:, 2].max() + Z1 + 0.05))[0]
for i, near in zip(cand, tree.query_ball_point(xyz[cand, :2], r=0.6)):
    if not near: continue
    P = poses[near]; dx, dy = xyz[i, 0] - P[:, 0], xyz[i, 1] - P[:, 1]
    c, s = np.cos(P[:, 3]), np.sin(P[:, 3])
    fx, fy, fz = c * dx + s * dy, -s * dx + c * dy, xyz[i, 2] - P[:, 2]
    if np.any((fx > X0) & (fx < X1) & (np.abs(fy) < HALF_W) & (fz > Z0) & (fz < Z1)):
        inside[i] = True
op = 1 / (1 + np.exp(-data[:, props.index("opacity")]))
print(f"{n} Gaussians; inside the swept car body: {inside.sum()} ({100 * inside.mean():.2f}%), "
      f"their opacity median {np.median(op[inside]) if inside.any() else 0:.2f} (all: {np.median(op):.2f})")
keep = data[~inside]
open(dst, "wb").write(head.replace(f"element vertex {n}", f"element vertex {len(keep)}").encode() + keep.tobytes())
print("wrote", dst, len(keep))
