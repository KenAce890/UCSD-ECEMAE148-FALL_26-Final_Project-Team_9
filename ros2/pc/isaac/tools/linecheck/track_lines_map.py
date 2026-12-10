"""World map of the yellow dashes and white lines seen by the line finder on the real dataset1 frames (poses from
transforms.json), and a centerline corrected to the dashes. Writes track_dataset1_lines.npz next to the sim:
  center (N,2) corrected centerline (world), s (N,), half_width (N,) line center to dash center per point,
  line_cells / dash_cells occupancy (5 cm, origin), for the lap counter (off-track) and checks."""
import glob, json, math, os, sys
import cv2, numpy as np
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
from lfcore import LF, W, Hh, rays, p, T as CAMT, plane_from_depth

TJ = {os.path.basename(f["file_path"])[:-4]: np.array(f["transform_matrix"]) for f in json.load(open("/mnt/c/Users/cngam/dataset1_splat_model/transforms.json"))["frames"]}
Y, Lw = [], []
for f in sorted(glob.glob(f"{DATA}/all_img/*.jpg")):
    b = os.path.basename(f)[:-4]; M = TJ[b]
    fwd = -M[:3, 2]; yaw = math.atan2(fwd[1], fwd[0]); c, s_ = math.cos(yaw), math.sin(yaw)
    bx, by = M[0, 3] - 0.292 * c, M[1, 3] - 0.292 * s_
    dep = cv2.imread(f"{DATA}/all_dep/{b}.png", cv2.IMREAD_UNCHANGED)
    LF._GEO.clear()
    r = LF.floor_lines(cv2.resize(cv2.imread(f), (W, Hh), interpolation=cv2.INTER_AREA), dep, None, {}, rays, CAMT, plane_from_depth(dep), p)
    for mask, out in ((r["yellow"], Y), (r["line"], Lw)):
        q = r["P"][mask][:, :2]; q = q[np.isfinite(q).all(1) & (np.hypot(q[:, 0], q[:, 1]) < 2.0)]
        if len(q): out.append(np.c_[bx + c * q[:, 0] - s_ * q[:, 1], by + s_ * q[:, 0] + c * q[:, 1]])
Y, Lw = np.vstack(Y), np.vstack(Lw)
print("dash points", len(Y), "line points", len(Lw))

z = np.load(os.path.join(H, '..', '..', '..', '..', 'tests', 'courtyard.npz')); A = json.load(open(os.path.join(H, '..', '..', 'courtyard_align.json')))["courtyard_to_world"]
C = (np.array(A["R"]) @ z["center"][:, :2].T).T + np.array(A["t"])
seg = np.diff(np.vstack([C, C[:1]]), axis=0); tan = seg / np.hypot(*seg.T)[:, None]; nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
ty, tl = cKDTree(Y), cKDTree(Lw)
off = np.full(len(C), np.nan); hw = np.full(len(C), np.nan)
for i in range(len(C)):
    idx = ty.query_ball_point(C[i], 0.8)
    if len(idx) < 20: continue
    d = Y[idx] - C[i]; al, ac = d @ tan[i], d @ nrm[i]
    m = np.abs(al) < 0.25
    m &= np.abs(ac) < 0.5                                  # this track's dashes, not the paint beside it
    if m.sum() >= 10: off[i] = np.median(ac[m])
ok = np.isfinite(off)
# fill gaps along s, smooth
S = np.r_[0, np.cumsum(np.hypot(*seg.T))][:len(C)]
offf = np.interp(S, S[ok], off[ok], period=S[-1] + np.hypot(*seg[-1]))
# other yellow paint beside the top straight (a second row ~0.3 m off) pulled single points: median over ~0.75 m first
from scipy.ndimage import median_filter
offm = median_filter(offf, size=15, mode="wrap")
k = 9; offs = np.convolve(np.r_[offm[-k:], offm, offm[:k]], np.ones(k) / k, "same")[k:-k]
C2 = C + nrm * offs[:, None]
for i in range(len(C2)):                                  # line center to dash center, each side
    idx = tl.query_ball_point(C2[i], 0.9)
    if len(idx) < 10: continue
    d = Lw[idx] - C2[i]; al, ac = d @ tan[i], d @ nrm[i]
    m = (np.abs(al) < 0.25) & (np.abs(ac) > 0.35)
    if m.sum() >= 6: hw[i] = np.median(np.abs(ac[m]))
print(f"old centerline vs the dashes: |offset| median {np.median(np.abs(off[ok])):.3f} m, p95 {np.percentile(np.abs(off[ok]), 95):.3f}, max {np.abs(off[ok]).max():.3f}; dashes found at {ok.mean():.0%} of the centerline")
hv = hw[np.isfinite(hw)]
print(f"line center to dash center: median {np.median(hv):.3f} m (p10 {np.percentile(hv, 10):.3f}, p90 {np.percentile(hv, 90):.3f}) at {np.isfinite(hw).mean():.0%} of points")
hwf = np.where(np.isfinite(hw), hw, np.median(hv))
np.savez(os.path.join(H, '..', '..', 'track_dataset1_lines.npz'), center=C2, s=S, half_width=hwf, dash_offset=offs,
         dashes=Y[::4].astype(np.float32), lines=Lw[::4].astype(np.float32))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(14, 6)); plt.plot(Lw[::20, 0], Lw[::20, 1], ",", color="0.6"); plt.plot(Y[::5, 0], Y[::5, 1], ",", color="orange")
plt.plot(C[:, 0], C[:, 1], "b-", lw=0.8, label="old centerline (courtyard.npz)"); plt.plot(C2[:, 0], C2[:, 1], "g-", lw=0.8, label="corrected to the dashes")
plt.axis("equal"); plt.legend(); plt.tight_layout(); plt.savefig("/mnt/c/Users/cngam/isaac_assets/check/track_centerline.png", dpi=90)
