"""Put the combined (dataset1 + phone video) COLMAP model into dataset1's metric world frame and write a nerfstudio dataset.
The combined model was grown from dataset1's model, so it is already close to that frame; a similarity fitted on the
dataset1 camera centres removes any drift from the extra bundle adjustment, then dataset1's world transform applies.
usage: combo_align.py DATASET1_DIR COMBO_DIR MODEL_DIR (relative to COMBO_DIR)"""
import json, os, sys
import numpy as np
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary, read_images_binary, read_points3D_binary, qvec2rotmat

D1, C, M = sys.argv[1], sys.argv[2], sys.argv[3]
M = M if os.path.isabs(M) else os.path.join(C, M)
wf = json.load(open(f"{D1}/world_frame.json"))
s1, A = wf["scale_m_per_colmap_unit"], np.array(wf["colmap_to_world_after_scale"])
d1t = json.load(open(f"{D1}/transforms.json"))
d1_pos = {os.path.basename(f["file_path"]): np.array(f["transform_matrix"])[:3, 3] for f in d1t["frames"]}

def centres(imgs):
    out = {}
    for im in imgs.values():
        R = qvec2rotmat(im.qvec); out[im.name] = (R, -R.T @ im.tvec)
    return out

old = centres(read_images_binary(f"{D1}/colmap/sparse/0/images.bin"))
cams = read_cameras_binary(f"{M}/cameras.bin")
imgs = read_images_binary(f"{M}/images.bin")
pts = read_points3D_binary(f"{M}/points3D.bin")
new = centres(imgs)
common = sorted(set(old) & set(new))
vid = sorted(n for n in new if n.startswith("v5932_"))
print(f"combined model: {len(new)} images ({len(common)} dataset1, {len(vid)} video), {len(pts)} points")
if len(vid) == 0: sys.exit("no video frames registered")

# similarity new -> old (Umeyama) on dataset1 camera centres
X = np.array([new[n][1] for n in common]); Y = np.array([old[n][1] for n in common])
mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
U, Sg, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
Dg = np.eye(3); Dg[2, 2] = np.sign(np.linalg.det(U @ Vt))
Rs = U @ Dg @ Vt; ss = np.trace(np.diag(Sg) @ Dg) / Xc.var(0).sum(); ts = my - ss * Rs @ mx
res = np.linalg.norm((ss * (Rs @ X.T)).T + ts - Y, axis=1) * s1
print(f"new->old similarity: scale {ss:.4f}, dataset1 camera shift after fit: median {np.median(res)*100:.1f} cm, "
      f"95% {np.percentile(res, 95)*100:.1f} cm")

def to_world_c2w(R_cw, Cn):
    m = np.eye(4); m[:3, :3] = Rs @ R_cw.T; m[:3, 3] = s1 * (ss * Rs @ Cn + ts)
    return A @ m

frames, chk = [], []
pin = {k: d1t[k] for k in ("w", "h", "fl_x", "fl_y", "cx", "cy")}
for name in sorted(new):
    R_cw, Cn = new[name]
    c2w = to_world_c2w(R_cw, Cn) @ np.diag([1, -1, -1, 1])
    stem = os.path.splitext(name)[0]
    f = {"file_path": f"images/{name}", "mask_path": f"masks/{stem}.png", "transform_matrix": c2w.tolist()}
    if name.startswith("v5932_"):
        cam = cams[imgs[[k for k, im in imgs.items() if im.name == name][0]].camera_id]
        fx, fy, cx, cy, k1, k2, p1, p2 = cam.params
        f.update(w=int(cam.width), h=int(cam.height), fl_x=fx, fl_y=fy, cx=cx, cy=cy, k1=k1, k2=k2, p1=p1, p2=p2)
    elif name in d1_pos:
        chk.append(np.linalg.norm(c2w[:3, 3] - d1_pos[name]))
    frames.append(f)
chk = np.array(chk)
print(f"dataset1 cameras vs their original metric poses: median {np.median(chk)*100:.1f} cm, max {chk.max()*100:.1f} cm")
vz = np.array([f["transform_matrix"][2][3] for f in frames if "v5932_" in f["file_path"]])
print(f"video camera height above floor: median {np.median(vz):.2f} m (range {np.percentile(vz,5):.2f}..{np.percentile(vz,95):.2f})")
vc = cams[imgs[[k for k, im in imgs.items() if im.name == vid[0]][0]].camera_id]
print(f"phone camera: {vc.model} {vc.width}x{vc.height} params {np.round(vc.params, 4).tolist()}")

P = np.array([p.xyz for p in pts.values()]); rgb = np.array([p.rgb for p in pts.values()]); err = np.array([p.error for p in pts.values()])
Pw = (A[:3, :3] @ (s1 * ((ss * (Rs @ P.T)).T + ts)).T).T + A[:3, 3]
keep = err < 2.0
with open(f"{C}/sparse_pc.ply", "w") as fh:
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {keep.sum()}\nproperty float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for p, c in zip(Pw[keep], rgb[keep]): fh.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")
json.dump({"camera_model": "OPENCV", **pin, "ply_file_path": "sparse_pc.ply", "frames": frames},
          open(f"{C}/transforms.json", "w"), indent=1)
json.dump({**wf, "combined_with": "IMG_5932.MOV phone walk-through", "n_registered": len(new), "n_video": len(vid),
           "n_points": int(keep.sum()), "new_to_old_similarity": {"scale": ss, "R": Rs.tolist(), "t": ts.tolist()}},
          open(f"{C}/world_frame.json", "w"), indent=1)
print(f"wrote {C}/transforms.json ({len(frames)} frames), sparse_pc.ply ({keep.sum()} points), world_frame.json")
