"""How close is the virtual edge (linefind.yellow_edges, from the yellow dashes) to the real white line, where both
are seen? usage: vcheck.py real|replay -> error stats per zone + overlay sheet (green = virtual edge, red = real line)"""
import json, os, sys, glob
import cv2, numpy as np
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
from lfcore import LF, K, D, R, T, W, Hh, rays, p, plane_from_depth

mode = sys.argv[1]
rows = {r[0][:-4]: r for r in json.load(open(f"{DATA}/frames_s.json"))}
src = f"{DATA}/img" if mode == "real" else "/mnt/c/Users/cngam/isaac_assets/replay_uturn"
half = p["track_width_m"] / 2
Rinv = R.T

def to_px(pts):
    """base_link floor points (z = 0) -> 320x200 image pixels through the real lens"""
    q = np.c_[pts, np.zeros(len(pts))] - T
    c = q @ R                                   # base -> optical (R: optical -> base)
    ok = c[:, 2] > 0.05
    if not ok.any(): return np.zeros((0, 2), int)
    uv, _ = cv2.projectPoints(np.ascontiguousarray(c[ok], np.float64).reshape(-1, 1, 3), np.zeros((3, 1)), np.zeros((3, 1)),
                              np.asarray(K, np.float64), np.asarray(D, np.float64).reshape(-1, 1))
    return (uv.reshape(-1, 2) * (W / 640.0)).astype(int)

stats = {}; sheet = []
for f in sorted(glob.glob(f"{src}/*.jpg")):
    b = os.path.basename(f)[:-4]; s = rows[b][1]
    if not (31.0 <= s <= 35.5): continue
    bgr = cv2.imread(f); dp = f"{DATA}/dep/{b}.png" if mode == "real" else f"{src}/{b}.png"
    dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
    small = cv2.resize(bgr, (W, Hh), interpolation=cv2.INTER_AREA)
    LF._GEO.clear()
    r = LF.floor_lines(small, dep, None, {}, rays, T, plane_from_depth(dep), p)
    ed = LF.yellow_edges(r["P"], r["yellow"], Hh, W, half)
    zone = "U-turn" if 33.9 <= s <= 34.5 else "approach/exit"
    st = stats.setdefault(zone, {"frames": 0, "edges": 0, "err": [], "cover": []})
    st["frames"] += 1
    vis = small.copy(); vis[r["line"].reshape(Hh, W)] = (0, 0, 255); vis[r["yellow"].reshape(Hh, W)] = (255, 160, 0)
    if ed is not None:
        st["edges"] += 1
        L = r["P"][r["line"]][:, :2]; L = L[np.isfinite(L).all(1) & (np.hypot(L[:, 0], L[:, 1]) < 3.0)]
        if len(L) > 20:
            tree = cKDTree(L)
            for e in ed:                        # each virtual edge vs the real line on that side, where one is near
                d = tree.query(e)[0]
                near = d < 0.35                 # a real line is there at all (else: the faded case, nothing to compare)
                if near.mean() > 0.3:
                    st["err"].append(float(np.median(d[near]))); st["cover"].append(float(near.mean()))
        for e in ed:
            for u, v in to_px(e):
                if 0 <= u < W and 0 <= v < Hh: cv2.circle(vis, (int(u), int(v)), 1, (0, 255, 0), -1)
    cv2.putText(vis, f"{mode} s {s:.1f}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    if 32.6 <= s <= 35.0: sheet.append((s, vis))
for z, st in stats.items():
    e = np.array(st["err"])
    print(f"[{mode}] {z:14s} frames {st['frames']:3d}  virtual edges made in {st['edges'] / st['frames']:.0%}; "
          f"where a real line is beside it: distance to it median {100 * np.median(e):.1f} cm, p90 {100 * np.percentile(e, 90):.1f} cm (n {len(e)})")
sheet.sort(key=lambda a: a[0]); pick = [sheet[i][1] for i in np.linspace(0, len(sheet) - 1, 8).astype(int)]
cv2.imwrite(f"/mnt/c/Users/cngam/isaac_assets/check/virtual_edges_{mode}.jpg", np.vstack([np.hstack(pick[i:i + 4]) for i in (0, 4)]))
