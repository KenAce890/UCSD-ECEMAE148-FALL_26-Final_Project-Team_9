"""Night camera for the sim: I' = m + c (I - m) + noise (m = image median), on the replay frames; pick c, sigma so the
line finder sees what it sees on the real frames (same poses)."""
import json, os, sys, glob
import cv2, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
from lfcore import run
rows = {r[0][:-4]: r for r in json.load(open(f"{DATA}/frames_s.json"))}
def night(bgr, c, sig, rng):
    f = bgr.astype(np.float32); m = np.median(f)
    f = m + c * (f - m)
    if sig: f += rng.normal(0, sig, f.shape[:2])[..., None] + rng.normal(0, sig * 0.5, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)
def stats(src, c=1.0, sig=0.0, depth_dir=None):
    rng = np.random.default_rng(0); out = []
    for f in sorted(glob.glob(f"{src}/*.jpg"))[::2]:
        b = os.path.basename(f)[:-4]; s = rows[b][1]
        if not (31.0 <= s <= 35.5): continue
        img = cv2.imread(f)
        if c != 1.0 or sig: img = night(img, c, sig, rng)
        dep = cv2.imread(f"{depth_dir or src}/{b}.png", cv2.IMREAD_UNCHANGED)
        o, _ = run(img, dep); out.append(o)
    yv = [o["yel_cand_v"][1] for o in out if o.get("yel_cand_v")]
    return (np.median([o["floor_v"] for o in out if o.get("floor_v")]), np.median(yv), np.median([o["dashes"] for o in out]),
            np.median([o["lines_px"] for o in out]), np.mean([o["line_strokes"] == 0 for o in out]))
fmt = lambda t: f"floor V {t[0]:5.1f}  dash V {t[1]:5.1f}  dashes {t[2]:3.0f}  line px {t[3]:5.0f}  no-line {t[4]:5.0%}"
print("real              ", fmt(stats(f"{DATA}/img", depth_dir=f"{DATA}/dep")))
for c, sig in [(1.0, 0), (0.6, 0), (0.6, 5), (0.5, 5), (0.45, 7), (0.4, 5)]:
    print(f"sim c {c:4.2f} noise {sig:2d}", fmt(stats("/mnt/c/Users/cngam/isaac_assets/replay_uturn", c, sig)))
