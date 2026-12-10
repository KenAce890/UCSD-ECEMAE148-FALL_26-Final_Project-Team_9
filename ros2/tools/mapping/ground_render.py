import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
def load(p):
    b = open(p, "rb").read(); h, body = b.split(b"end_header\n", 1)
    names = [l.split()[-1].decode() for l in h.splitlines() if l.startswith(b"property")]
    a = np.frombuffer(body, np.float32).reshape(-1, len(names)); return {n: a[:, i].astype(np.float64) for i, n in enumerate(names)}
def ground(path, W):
    d = load(path)
    P = np.stack([d["x"], d["y"], d["z"]], 1)
    C = np.clip(0.5 + 0.28209479 * np.stack([d["f_dc_0"], d["f_dc_1"], d["f_dc_2"]], 1), 0, 1)
    A = 1 / (1 + np.exp(-d["opacity"]))
    s = np.exp(np.stack([d["scale_0"], d["scale_1"], d["scale_2"]], 1))
    q = np.stack([d["rot_0"], d["rot_1"], d["rot_2"], d["rot_3"]], 1); q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
    M = R * s[:, None, :]; Sig = M @ M.transpose(0, 2, 1)
    # ground plane z = ax + by + c, fitted to the dominant low surface
    keep = P[:, 2] < np.percentile(P[:, 2], 60)
    for tol in (0.3, 0.15, 0.08):
        X = np.c_[P[keep, 0], P[keep, 1], np.ones(keep.sum())]
        coef = np.linalg.lstsq(X, P[keep, 2], rcond=None)[0]
        res = P[:, 2] - np.c_[P[:, 0], P[:, 1], np.ones(len(P))] @ coef
        keep = np.abs(res) < tol
    g = (np.abs(res) < 0.07) & (A > 0.25) & (s.max(1) < 0.15)
    # isolated specks: fewer than 3 ground Gaussians in the 10 cm cell and its neighbours
    cell = np.floor(P[g, :2] / 0.1).astype(int); key = cell[:, 0] * 100003 + cell[:, 1]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    lut = dict(zip(u, cnt)); near = np.zeros(len(key))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k2 = (cell[:, 0] + dx) * 100003 + cell[:, 1] + dy
            near += np.array([lut.get(k, 0) for k in k2])
    gi = np.nonzero(g)[0][near >= 4]
    print(path.split('/')[-2], "ground Gaussians", len(gi), "of", len(P), "plane", coef.round(3))
    # principal axes of the ground so the track runs left to right
    xy = P[gi, :2]; m = xy.mean(0); ev = np.linalg.eigh(np.cov((xy - m).T))[1][:, ::-1]
    if np.linalg.det(ev) < 0: ev[:, 1] *= -1
    uv = (xy - m) @ ev; uv[:, 1] *= -1
    J = np.zeros((len(gi), 2, 3)); J[:, 0, :2] = ev[:, 0]; J[:, 1, :2] = -ev[:, 1]
    S2 = J @ Sig[gi] @ J.transpose(0, 2, 1)
    lo, hi = np.percentile(uv, 0.5, 0), np.percentile(uv, 99.5, 0)
    ppm = (W - 80) / (hi[0] - lo[0]); H = int((hi[1] - lo[1]) * ppm) + 80
    img = np.zeros((H, W, 3)); acc = np.zeros((H, W, 1))
    order = np.argsort(res[gi])            # lowest first, so the surface on top wins
    for k in order:
        i = gi[k]; cx = (uv[k, 0] - lo[0]) * ppm + 40; cy = (uv[k, 1] - lo[1]) * ppm + 40
        S = S2[k] * ppm * ppm + np.eye(2) * 0.3; r = 3 * np.sqrt(max(S[0, 0], S[1, 1]))
        x0, x1, y0, y1 = int(max(0, cx - r)), int(min(W, cx + r + 1)), int(max(0, cy - r)), int(min(H, cy + r + 1))
        if x0 >= x1 or y0 >= y1: continue
        Si = np.linalg.inv(S); Xg, Yg = np.meshgrid(np.arange(x0, x1) + .5 - cx, np.arange(y0, y1) + .5 - cy)
        a = (A[i] * np.exp(-.5 * (Si[0, 0] * Xg * Xg + 2 * Si[0, 1] * Xg * Yg + Si[1, 1] * Yg * Yg)))[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + C[i] * a; acc[y0:y1, x0:x1] = acc[y0:y1, x0:x1] * (1 - a) + a
    img = img / np.maximum(acc, 1e-3) * np.minimum(acc / 0.6, 1)   # normalise thin coverage, fade the edges
    out = np.clip(img * 1.25, 0, 1) ** (1 / 1.15)                  # night footage: lift it a little
    return Image.fromarray((out * 255).astype(np.uint8)), ppm, len(gi)
W = 2600
f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
ims = []
for path, tag in zip(sys.argv[2::2], sys.argv[3::2]):
    im, ppm, n = ground(path, W); dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 50], fill=(0, 0, 0)); dr.text((16, 8), f"{tag}: ground only, from above ({n:,} Gaussians)", fill=(255, 255, 255), font=f)
    dr.rectangle([20, im.height - 30, 20 + ppm, im.height - 22], fill=(255, 255, 255)); dr.text((30 + ppm, im.height - 48), "1 m", fill=(255, 255, 255), font=f)
    ims.append(im)
c = Image.new("RGB", (W, sum(i.height for i in ims) + 10 * (len(ims) - 1)), (30, 30, 30)); y = 0
for i in ims: c.paste(i, (0, y)); y += i.height + 10
c.save(sys.argv[1]); print("saved", sys.argv[1])
