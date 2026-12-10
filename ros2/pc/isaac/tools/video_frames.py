"""Pick the sharpest frames of a phone walk-around video for photogrammetry.
The video is split into --n equal time windows; in each, the frame with the highest variance of Laplacian is kept,
resized so its long side is --long px.  Writes OUT/images/frame_NNNNN.jpg and OUT/frames.csv.
usage: video_frames.py VIDEO OUT [--n 200] [--long 1920] [--skip-start S] [--skip-end S] [--only RANGES]
  --only "0-28,50-65" keeps frames from those second ranges only (e.g. while the object stayed still)."""
import argparse, os
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--long", type=int, default=1920)
ap.add_argument("--only", default="")
a = ap.parse_args()
os.makedirs(f"{a.out}/images", exist_ok=True)

cap = cv2.VideoCapture(a.video)     # OpenCV applies the phone's rotation flag
N, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
ranges = [tuple(float(x) for x in r.split("-")) for r in a.only.split(",") if r]
keep_t = lambda t: not ranges or any(lo <= t <= hi for lo, hi in ranges)
usable = [i for i in range(N) if keep_t(i / fps)]
edges = np.linspace(0, len(usable), a.n + 1).astype(int)
win_of = {f: w for w in range(a.n) for f in usable[edges[w]:edges[w + 1]]}

best = {}   # window -> (sharpness, frame index, image)
i = 0
while True:
    ok, im = cap.read()
    if not ok: break
    w = win_of.get(i)
    if w is not None:
        g = cv2.cvtColor(cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        s = cv2.Laplacian(g, cv2.CV_64F).var()
        if w not in best or s > best[w][0]:
            best[w] = (s, i, im)
    # write a window as soon as it is complete, so only one image per window is held
    if w is not None and i == usable[edges[w + 1] - 1] and w in best:
        s, fi, img = best[w]
        h, wd = img.shape[:2]; k = a.long / max(h, wd)
        if k < 1: img = cv2.resize(img, (round(wd * k), round(h * k)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"{a.out}/images/frame_{w:05d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        best[w] = (s, fi, None)
    i += 1

rows = sorted((w, fi, round(s, 1)) for w, (s, fi, _) in best.items())
with open(f"{a.out}/frames.csv", "w") as f:
    f.write("idx,video_frame,time_s,sharpness\n")
    for w, fi, s in rows: f.write(f"{w},{fi},{fi / fps:.2f},{s}\n")
sh = np.array([r[2] for r in rows])
print(f"{os.path.basename(a.video)}: {N} frames @ {fps:.0f} fps, {len(usable)} usable -> kept {len(rows)}; "
      f"sharpness median {np.median(sh):.0f}, 10th pct {np.percentile(sh, 10):.0f}")
