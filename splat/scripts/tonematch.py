"""track_combo -> track_combo_tm: phone frames tone-matched to the OAK (per-channel CDF matching on the lower half,
pooled over all frames of each camera); OAK frames and everything else linked."""
import json, os, numpy as np, cv2
S = os.path.expanduser("~/splat/track_combo"); D = os.path.expanduser("~/splat/track_combo_tm")
os.makedirs(f"{D}/images", exist_ok=True)
fr = json.load(open(f"{S}/transforms.json"))["frames"]
isph = lambda f: os.path.basename(f["file_path"]).startswith("v")
def hist(sel):
    h = np.zeros((3, 256))
    for f in sel:
        im = cv2.imread(f"{S}/{f['file_path']}"); m = cv2.imread(f"{S}/{f['mask_path']}", 0)
        low = slice(im.shape[0] // 2, None); ok = m[low] > 0
        for c in range(3): h[c] += np.bincount(im[low][..., c][ok], minlength=256)
    return np.cumsum(h, 1) / h.sum(1, keepdims=True)
co, cp = hist([f for f in fr if not isph(f)][::10]), hist([f for f in fr if isph(f)][::2])
lut = np.stack([np.interp(cp[c], co[c], np.arange(256)) for c in range(3)]).round().clip(0, 255).astype(np.uint8)
print("phone -> OAK, values 60/120/180/240:", [[int(lut[c, v]) for v in (60, 120, 180, 240)] for c in range(3)])
for name in ["colmap", "masks", "masks_colmap", "sparse_pc.ply", "transforms.json", "world_frame.json", "pinhole.json"]:
    if not os.path.lexists(f"{D}/{name}"): os.symlink(f"{S}/{name}", f"{D}/{name}")
n = 0
for f in fr:
    src, dst = f"{S}/{f['file_path']}", f"{D}/{f['file_path']}"
    if os.path.lexists(dst): continue
    if isph(f):
        im = cv2.imread(src); out = np.stack([cv2.LUT(im[..., c], lut[c]) for c in range(3)], -1)
        cv2.imwrite(dst, out, [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    else:
        os.symlink(src, dst)
# the 143 unregistered phone images are not in transforms.json: nothing to do
print("tone-matched", n, "phone frames")
ph = [f for f in fr if isph(f)]
pick = [ph[len(ph) // 4], ph[len(ph) // 2]]
cv2.imwrite("/mnt/c/Users/cngam/isaac_assets/check/tonematch.jpg", np.vstack([np.hstack([cv2.resize(cv2.imread(f"{S}/{f['file_path']}"), (480, 270)), cv2.resize(cv2.imread(f"{D}/{f['file_path']}"), (480, 270))]) for f in pick]))
