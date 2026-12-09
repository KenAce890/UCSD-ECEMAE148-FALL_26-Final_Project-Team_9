"""dataset1 frames -> s along the courtyard centerline (splat world); pick the U-turn frames + a sample of the rest."""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
z = np.load(os.path.join(H, '..', '..', '..', '..', 'tests', 'courtyard.npz')); A = json.load(open(os.path.join(H, '..', '..', 'courtyard_align.json')))["courtyard_to_world"]
C = (np.array(A["R"]) @ z["center"][:, :2].T).T + np.array(A["t"])
seg = np.diff(np.vstack([C, C[:1]]), axis=0); S = np.r_[0, np.cumsum(np.hypot(*seg.T))]
# curvature along s
h = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0])); ds = np.hypot(*seg.T)
k = np.convolve(np.gradient(h) / np.maximum(ds, 1e-6), np.ones(6) / 6, "same")
tight = np.abs(k) > 1 / 1.4
runs = []
for i in np.nonzero(tight)[0]:
    if runs and S[i] - runs[-1][1] < 0.5: runs[-1][1] = S[i]
    else: runs.append([S[i], S[i]])
print("radius < 1.4 m at s:", [(round(a, 1), round(b, 1)) for a, b in runs])
T = json.load(open("/mnt/c/Users/cngam/dataset1_splat_model/transforms.json"))
rows = []
for f in T["frames"]:
    M = np.array(f["transform_matrix"]); p = M[:3, 3]; fwd = -M[:3, 2]          # nerfstudio: camera looks down -z
    d = p[:2] - C; t = np.clip(np.einsum("ij,ij->i", d, seg[:len(C)]) / np.einsum("ij,ij->i", seg, seg), 0, 1)
    q = C + seg * t[:, None]; j = int(np.argmin(np.hypot(*(p[:2] - q).T)))
    s = S[j] + t[j] * ds[j]; tan = seg[j] / ds[j]
    lat = float(np.cross(tan, p[:2] - q[j])); along = float(fwd[:2] @ tan / max(1e-6, np.hypot(*fwd[:2])))
    rows.append((os.path.basename(f["file_path"]), round(float(s), 2), round(lat, 2), round(along, 2)))
json.dump(rows, open(f"{DATA}/frames_s.json", "w"))
ss = np.array([r[1] for r in rows])
print("frames", len(rows), "s range", ss.min(), ss.max())
for a, b in runs:
    m = (ss > a - 1.5) & (ss < b + 1.0)
    print(f"U-turn s {a:.1f}-{b:.1f}: {m.sum()} frames, direction along track (+1 = forward) median",
          np.median([r[3] for r, mm in zip(rows, m) if mm]) if m.any() else None)
