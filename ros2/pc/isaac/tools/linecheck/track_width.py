"""Track half-width measured on the real frames: distance from each white-line point to the dash center line."""
import json, os, sys, glob
import cv2, numpy as np
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
from lfcore import LF, T, W, Hh, rays, p, plane_from_depth
rows = {r[0][:-4]: r for r in json.load(open(f"{DATA}/frames_s.json"))}
out = {}
for f in sorted(glob.glob(f"{DATA}/img/*.jpg")):
    b = os.path.basename(f)[:-4]; s = rows[b][1]
    dep = cv2.imread(f"{DATA}/dep/{b}.png", cv2.IMREAD_UNCHANGED)
    LF._GEO.clear()
    r = LF.floor_lines(cv2.resize(cv2.imread(f), (W, Hh), interpolation=cv2.INTER_AREA), dep, None, {}, rays, T, plane_from_depth(dep), p)
    ed = LF.yellow_edges(r["P"], r["yellow"], Hh, W, 0.565, extend=0.0)
    if ed is None: continue
    C = (ed[0] + ed[1]) / 2                        # the dash center line samples (dash span only)
    L = r["P"][r["line"]][:, :2]; L = L[np.isfinite(L).all(1)]
    if len(L) < 20 or len(C) < 4: continue
    d, i = cKDTree(C).query(L)
    inner = (i > 0) & (i < len(C) - 1)             # beside the dashes, not past their ends
    d = d[inner & (d > 0.35) & (d < 0.9)]
    if len(d) > 10:
        z = "U-turn 33.9-34.5" if 33.9 <= s <= 34.5 else "near U-turn 31-35.5" if 31 <= s <= 35.5 else "rest"
        out.setdefault(z, []).append(float(np.median(d)))
for z, v in out.items():
    v = np.array(v)
    print(f"{z:20s} frames {len(v):3d}: line-to-dash distance median {v.mean() and np.median(v):.3f} m (p25 {np.percentile(v, 25):.3f}, p75 {np.percentile(v, 75):.3f}) -> width {2 * np.median(v):.2f} m")
