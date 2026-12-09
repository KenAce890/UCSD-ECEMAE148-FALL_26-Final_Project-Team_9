"""Load the METRIC splat .ply with plain gsplat (as a sim would) and render held-out camera poses.
usage: render_check.py TRACK_DIR METRIC_PLY OUT_JPG"""
import json, sys, os
import numpy as np, torch, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply
from gsplat import rasterization

T, ply, out = sys.argv[1:4]
v = read_ply(ply); dev = "cuda"
f = lambda names: torch.tensor(np.stack([v[n] for n in names], -1), device=dev)
means = f(["x", "y", "z"])
quats = torch.nn.functional.normalize(f(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=-1)
scales = torch.exp(f(["scale_0", "scale_1", "scale_2"]))
opac = torch.sigmoid(torch.tensor(v["opacity"], device=dev))
rest = sorted([n for n in v.dtype.names if n.startswith("f_rest_")], key=lambda n: int(n.split("_")[-1]))
dc = f(["f_dc_0", "f_dc_1", "f_dc_2"])[:, None, :]
K_rest = len(rest) // 3
sh = torch.cat([dc, f(rest).reshape(-1, 3, K_rest).transpose(1, 2)], 1)   # [N, K, 3]
deg = int(np.sqrt(sh.shape[1])) - 1

meta = json.load(open(f"{T}/transforms.json"))
# intrinsics at the top or per frame (track_combo: car + phone frames); score the car's frames only (pinhole)
frames = [fr for fr in meta["frames"] if not os.path.basename(fr["file_path"]).startswith("v")]
cam = lambda fr, k: fr.get(k, meta.get(k))
psnrs, tiles = [], []
eval_ids = list(range(0, len(frames), 10))          # the held-out frames (eval-interval 10)
for i in eval_ids:
    c2w = np.array(frames[i]["transform_matrix"]) @ np.diag([1, -1, -1, 1])   # OpenGL -> OpenCV
    view = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=dev)[None]
    fr = frames[i]; W, H = int(cam(fr, "w")), int(cam(fr, "h"))
    K = torch.tensor([[cam(fr, "fl_x"), 0, cam(fr, "cx")], [0, cam(fr, "fl_y"), cam(fr, "cy")], [0, 0, 1]], device=dev, dtype=torch.float32)
    with torch.no_grad():
        img, alpha, _ = rasterization(means, quats, scales, opac, sh, view, K[None], W, H, sh_degree=deg)
    r = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
    gt = cv2.imread(f"{T}/{frames[i]['file_path']}")
    m = cv2.imread(f"{T}/{frames[i]['mask_path']}", 0) > 0
    mse = ((r.astype(np.float32) - gt.astype(np.float32)) ** 2)[m].mean()
    psnrs.append(10 * np.log10(255 ** 2 / mse))
    if i in (eval_ids[5], eval_ids[30], eval_ids[60], eval_ids[85]):
        tiles.append(np.hstack([cv2.resize(gt, (640, 400)), cv2.resize(r, (640, 400))]))
print(f"metric-ply render check on {len(eval_ids)} held-out views: PSNR mean {np.mean(psnrs):.2f} dB, "
      f"min {np.min(psnrs):.2f}, median {np.median(psnrs):.2f}  ({len(v)} gaussians, SH deg {deg})")
cv2.imwrite(out, np.vstack(tiles))
