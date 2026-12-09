"""Person masks for undistorted frames.
Writes  DIR/masks/<stem>.png          (nerfstudio: 255 keep, 0 ignore)
        DIR/masks_colmap/<name>.png   (COLMAP: <image name>.png, 0 = no features)
usage: masks.py DIR [--preview PATH]"""
import sys, os, glob, argparse
import numpy as np, cv2, torch
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--preview")
a = ap.parse_args()
os.makedirs(f"{a.dir}/masks", exist_ok=True); os.makedirs(f"{a.dir}/masks_colmap", exist_ok=True)
model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).cuda().eval()
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
files = sorted(glob.glob(f"{a.dir}/images/*.jpg"))
n_people, frac, previews = 0, [], []
with torch.no_grad():
    for i in range(0, len(files), 8):
        batch = files[i:i + 8]
        ims = [cv2.imread(f) for f in batch]
        ts = [torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float().cuda() / 255 for im in ims]
        for f, im, out in zip(batch, ims, model(ts)):
            keep = (out["labels"] == 1) & (out["scores"] > 0.25)
            m = (out["masks"][keep, 0] > 0.4).any(0).cpu().numpy().astype(np.uint8) if keep.any() else np.zeros(im.shape[:2], np.uint8)
            m = cv2.dilate(m, kernel)
            keepmask = np.where(m > 0, 0, 255).astype(np.uint8)
            stem = os.path.splitext(os.path.basename(f))[0]
            cv2.imwrite(f"{a.dir}/masks/{stem}.png", keepmask)
            cv2.imwrite(f"{a.dir}/masks_colmap/{os.path.basename(f)}.png", keepmask)
            n_people += bool(keep.any()); frac.append((m > 0).mean())
            if a.preview and stem in ("frame_00790", "frame_00800", "frame_00810", "frame_00320"):
                v = im.copy(); v[m > 0] = (0.4 * v[m > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
                previews.append(cv2.resize(v, (640, 400)))
print(f"frames with people: {n_people}/{len(files)}; masked area mean {np.mean(frac):.3f} max {np.max(frac):.3f}")
if a.preview:
    cv2.imwrite(a.preview, np.vstack([np.hstack(previews[:2]), np.hstack(previews[2:4])]))
