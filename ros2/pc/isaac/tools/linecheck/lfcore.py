"""Yellow dashes + white lines in the U-turn, with the costmap's own line finder (linefind.floor_lines).
usage: analyze.py real            (dataset1 night frames, depth used for the floor plane and floor test)
       analyze.py sim RUN FRAMES  (sim frames from robocar_isaac.py --save-frames; s from /sim/ground_truth)"""
import glob, json, math, os, sys
import cv2, numpy as np, yaml
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
import importlib.util
ROS2 = os.path.normpath(os.path.join(H, '..', '..', '..', '..'))   # team9/ros2
_spec = importlib.util.spec_from_file_location('linefind', os.path.join(ROS2, 'src/robocar26_navigation/robocar26_navigation/linefind.py'))
LF = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(LF)   # the stack's line finder, as the costmap runs it

K = np.array([[283.9478759765625, 0, 322.79638671875], [0, 283.9478759765625, 197.9774627685547], [0, 0, 1]])
D = np.array([0.7116734981536865, -0.07642339169979095, -0.00010371751704951748, 4.005104710813612e-05,
              -0.011761089786887169, 1.0507802963256836, 0.060892123728990555, -0.04389316216111183])
pc, ps = math.cos(0.044), math.sin(0.044)
R = np.array([[0, -ps, pc], [-1, 0, 0], [0, -pc, -ps]])        # optical -> base_link (camera pitched down 0.044)
T = np.array([0.292, 0.0, 0.237])
W, Hh = 320, 200
rays = LF.pixel_rays(K, (640, 400), W, Hh, R, D)
y = yaml.safe_load(open(os.environ.get('NAV_YAML', os.path.join(ROS2, 'src/robocar26_navigation/config/navigation.yaml'))))
Pm = next(v["ros__parameters"] for k, v in y.items() if "line_v_min" in v.get("ros__parameters", {}))
g = lambda k, d: Pm.get(k, d)
p = {"v_min": g("line_v_min", 170), "v_rel": g("line_v_above_track", 45), "s_max": g("line_s_max", 50),
     "v_min_dark": g("line_v_min_dark", 170), "v_dark_above": g("line_v_dark_above_floor", 35),
     "v_rel_dark": g("line_v_above_track_dark", 45), "min_len_px": g("line_min_length_px", 20),
     "track_dilate": g("track_mask_dilate_px", 10), "local_px": g("line_local_px", 31),
     "max_width_m": g("line_max_width_m", 0.10), "min_len_m": g("line_min_length_m", 0.3),
     "white_balance": g("line_white_balance", True), "max_range": g("max_range_m", 3.0),
     "yellow_pair": g("line_yellow_pair", True), "track_width_m": g("track_width_m", 1.13),
     "y_h_min": g("yellow_h_min", 12), "y_h_max": g("yellow_h_max", 40), "y_s_min": g("yellow_s_min", 60),
     "y_v_min": g("yellow_v_min", 60), "y_s_above": g("yellow_s_above_floor", 35),
     "y_local_px": g("yellow_local_px", 25), "median_px": g("line_median_px", 3),
     "y_pair_tol_m": g("yellow_pair_tol_m", 0.22), "y_pair_frac": g("yellow_pair_frac", 0.5), "bumper_x": 0.419}
for kv in os.environ.get("LFSET", "").split(","):
    if kv: k_, v_ = kv.split("="); p[k_] = type(p[k_])(float(v_)) if not isinstance(p[k_], bool) else v_ == "1"

cap = {}
_orig = LF.pair_with_yellow
def _wrap(hsv, P, floor, line, h, w, pp):
    cap.update(hsv=hsv.copy(), floor=floor.copy(), h=h, line_before=line.copy())
    return _orig(hsv, P, floor, line, h, w, pp)
LF.pair_with_yellow = _wrap

def plane_from_depth(dep):
    if dep is None: return (0.0, 0.0, 0.0)
    z = dep.astype(np.float64) / 1000
    v, u = np.mgrid[0:400, 0:640]
    xn, yn = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]         # real depth is a K pinhole image
    pts = np.stack([xn * z, yn * z, z], -1).reshape(-1, 3) @ R.T + T
    ok = (z.ravel() > 0.1) & (pts[:, 0] > 0.6) & (pts[:, 0] < 2.5) & (np.abs(pts[:, 2]) < 0.1)
    if ok.sum() < 2000: return (0.0, 0.0, 0.0)
    q = pts[ok]; A = np.c_[q[:, 0], q[:, 1], np.ones(len(q))]
    sol = np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
    keep = np.abs(q[:, 2] - A @ sol) < 0.02
    sol = np.linalg.lstsq(A[keep], q[:, 2][keep], rcond=None)[0]
    return tuple(float(x) for x in sol)

def run(bgr, dep):
    small = cv2.resize(bgr, (W, Hh), interpolation=cv2.INTER_AREA)
    LF._GEO.clear(); cap.clear()
    r = LF.floor_lines(small, dep, None, {}, rays, T, plane_from_depth(dep), p)
    out = {"lines_px": int(r["line"].sum())}
    yel = r["yellow"].reshape(Hh, W).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(yel, connectivity=8)
    P = r["P"].reshape(Hh, W, 3)
    dashes = []
    for k in range(1, n):
        m = lab == k; q = P[m][:, :2]; q = q[np.isfinite(q).all(1)]
        if len(q): dashes.append((float(np.median(q[:, 0])), float(np.median(q[:, 1]))))
    out["dashes"] = len(dashes); out["dash_xy"] = dashes
    ln = r["line"].reshape(Hh, W).astype(np.uint8)
    nl, labl, stl, _ = cv2.connectedComponentsWithStats(ln, connectivity=8)
    out["line_strokes"] = int((stl[1:, cv2.CC_STAT_AREA] >= 10).sum()) if nl > 1 else 0
    if "hsv" in cap:                                   # yellow-looking paint before the brightness test
        hsv, fl, hc = cap["hsv"], cap["floor"], cap["h"]
        k_ = p["y_local_px"]
        s_top = cv2.morphologyEx(hsv[..., 1], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k_, k_))).ravel()
        hue, sat, val = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
        cand = fl & (hue >= p["y_h_min"]) & (hue <= p["y_h_max"]) & (s_top >= p["y_s_above"]) & (sat >= p["y_s_min"])
        out["yel_cand_px"] = int(cand.sum())
        out["yel_cand_v"] = [float(x) for x in np.percentile(val[cand], [10, 50, 90])] if cand.sum() >= 5 else None
        out["yel_pass_v"] = float((val[cand] >= p["y_v_min"]).mean()) if cand.sum() >= 5 else None
        out["floor_v"] = float(np.median(val[fl])) if fl.any() else None
        full_c = np.zeros(Hh * W, bool); full_c[Hh * W - len(cand):] = cand
        out["_cand"] = full_c.reshape(Hh, W)
    out["_line"], out["_yel"] = ln > 0, yel > 0
    lb = cap.get("line_before")
    out["before_px"] = int(lb.sum()) if lb is not None else out["lines_px"]
    return out, small

def overlay(small, o, label):
    im = small.copy()
    if "_cand" in o: im[o["_cand"] & ~o["_yel"]] = (255, 0, 255)       # yellow-ish but dropped
    im[o["_yel"]] = (255, 160, 0); im[o["_line"]] = (0, 0, 255)
    cv2.putText(im, label, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return im

