#!/usr/bin/env python3
"""costmap_mosaic.py COSTMAP.npz CORRECTIONS.json OUT.png : one track map from every costmap of a drive.

Each 0.5 s costmap (odom frame) is moved into RTAB-Map's loop-closed frame with the map->odom correction at its time,
and only what the car saw fresh (within NEAR m of it) is counted. Per 5 cm cell: how often it was a white line, track,
or off the track. Left: EKF only (no correction); right: loop-closed.
"""
import sys, json, math, numpy as np
from PIL import Image, ImageDraw, ImageFont

Z = np.load(sys.argv[1]); C = json.load(open(sys.argv[2]))["corrections"]; OUT = sys.argv[3]
NEAR, RES = 2.5, 0.05
ct = np.array([c[0] for c in C]); cx = np.array([c[1] for c in C]); cy = np.array([c[2] for c in C]); cw = np.unwrap([c[3] for c in C])


def corr(t, on):
    if not on:
        return 0.0, 0.0, 0.0
    return np.interp(t, ct, cx), np.interp(t, ct, cy), np.interp(t, ct, cw)


def mosaic(on):
    pts = {"line": [], "track": [], "off": [], "seen": []}; path = []
    for k in range(len(Z["t"])):
        t = Z["t"][k]; L = Z["local"][k].astype(np.int16); W = Z["walls"][k].astype(np.int16)
        ox, oy, r = Z["lo"][k]; wx, wy, wr = Z["wo"][k]; px, py, _ = Z["pose"][k]
        a, b, w = corr(t, on); c, s = math.cos(w), math.sin(w)
        tf = lambda x, y: (a + c * x - s * y, b + s * x + c * y)
        j, i = np.indices(L.shape); x = ox + (i + .5) * r; y = oy + (j + .5) * r
        near = np.hypot(x - px, y - py) < NEAR
        for name, m in (("seen", near & (L >= 0)), ("off", near & (L == 70))):
            pts[name].append(np.stack(tf(x[m], y[m]), 1))
        jw, iw = np.indices(W.shape); xw = wx + (iw + .5) * wr; yw = wy + (jw + .5) * wr
        nw = np.hypot(xw - px, yw - py) < NEAR
        m = nw & (W >= 100); pts["line"].append(np.stack(tf(xw[m], yw[m]), 1))
        path.append(tf(px, py))
    P = {k: np.concatenate(v) for k, v in pts.items()}; path = np.array(path)
    return P, path


def render(P, path, lo, hi, title, ppm):
    Wd, Hd = int((hi[0] - lo[0]) * ppm), int((hi[1] - lo[1]) * ppm)
    def hist(p):
        h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=[Wd, Hd], range=[[lo[0], hi[0]], [lo[1], hi[1]]]); return h.T[::-1]
    seen, line, off = hist(P["seen"]), hist(P["line"]), hist(P["off"])
    fl = line / np.maximum(seen, 1); fo = off / np.maximum(seen, 1)
    img = np.zeros((Hd, Wd, 3)); img[:] = (0.07, 0.07, 0.08)
    sm = seen > 0
    img[sm] = (0.36, 0.37, 0.38)                                         # track (seen, not off-track)
    img[sm & (fo > 0.5)] = (0.33, 0.20, 0.33)                            # off the track: violet
    li = np.clip((fl - 0.15) / 0.45, 0, 1)[..., None]                    # white line: how often it was seen as one
    img = img * (1 - li) + li * np.array([1.0, 1.0, 1.0])
    im = Image.fromarray((img * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    pp = [((x - lo[0]) * ppm, (hi[1] - y) * ppm) for x, y in path]
    d.line(pp, fill=(70, 170, 255), width=2)
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 30)
    d.rectangle([0, 0, Wd, 44], fill=(0, 0, 0)); d.text((14, 6), title, fill=(255, 255, 255), font=f)
    d.rectangle([20, Hd - 30, 20 + ppm, Hd - 22], fill=(255, 255, 255)); d.text((30 + ppm, Hd - 50), "1 m", fill=(255, 255, 255), font=f)
    return im


A, pa = mosaic(False); B, pb = mosaic(True)
allp = np.concatenate([A["seen"], B["seen"]])
lo = np.percentile(allp, 0.5, 0) - 0.5; hi = np.percentile(allp, 99.5, 0) + 0.5
ppm = 1400 / (hi[0] - lo[0])
ia = render(A, pa, lo, hi, "Costmap map, EKF positions only", ppm)
ib = render(B, pb, lo, hi, "Costmap map, after RTAB-Map loop closure", ppm)
out = Image.new("RGB", (ia.width * 2 + 12, ia.height), (40, 40, 40)); out.paste(ia, (0, 0)); out.paste(ib, (ia.width + 12, 0))
out.save(OUT); ib.save(OUT.replace(".png", "_rtabmap.png")); print("saved", OUT, len(Z["t"]), "costmaps")
