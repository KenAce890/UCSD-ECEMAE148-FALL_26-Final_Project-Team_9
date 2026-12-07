"""
Per-frame vision for the costmap, without ROS (so it can be tested on its own):
floor point of every pixel, which pixels are clear floor, which are white track lines, the track mask.
"""
import cv2
import numpy as np


def pixel_rays(K, full_wh, w, h, R):
    """rays (optical z = 1) of a w x h image scaled from the full camera image, turned into base_link."""
    sx = full_wh[0] / w
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid((np.arange(w) + 0.5) * sx - 0.5, (np.arange(h) + 0.5) * sx - 0.5)
    ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], -1).reshape(-1, 3)
    return ray @ R.T


def floor_lines(bgr, depth_mm, inst, ids, rays, t, plane, p):
    """
    bgr: color at w x h (already scaled), depth_mm: aligned depth (any size) or None, inst: model instance image
    (any size) or None, ids: {"racetrack": [...], "obstacle": [...], "person": [...]}; rays from pixel_rays;
    t: camera position in base_link; plane (a, b, c): floor z = a x + b y + c in base_link; p: settings dict.
    Returns dict: P (floor point per pixel, base_link), floor (clear floor pixels), line, track (or None), track_near.
    """
    h, w = bgr.shape[:2]
    a, b, c = plane
    d = rays
    den = d[:, 2] - a * d[:, 0] - b * d[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (c + a * t[0] + b * t[1] - t[2]) / den
        P = t + d * s[:, None]
    floor = (s > 0.05) & np.isfinite(s) & (P[:, 0] - p["bumper_x"] < p["max_range"]) & (P[:, 0] > p["bumper_x"] - 0.3) & \
        (np.abs(P[:, 1]) < 3.0)
    if depth_mm is not None:                       # something standing in front of the floor there: not floor
        z = cv2.resize(depth_mm, (w, h), interpolation=cv2.INTER_NEAREST).ravel().astype(np.float32) / 1000.0
        floor &= ~((z > 0) & (z < 0.9 * s - 0.03))
    track = track_near = None
    objects = np.zeros(w * h, bool)
    if inst is not None:
        im = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
        if ids.get("racetrack"):
            tm = np.isin(im, ids["racetrack"]).astype(np.uint8)
            k = 2 * p["track_dilate"] + 1
            track = tm.ravel() > 0
            track_near = cv2.dilate(tm, np.ones((k, k), np.uint8)).ravel() > 0
        objects = np.isin(im, ids.get("obstacle", []) + ids.get("person", [])).ravel()
    floor &= ~objects
    on = floor & track if track is not None else floor
    # white balance on the track surface (gray): under warm/cold lamps a white line is tinted, not "colorless"
    if p.get("white_balance", True) and on.sum() > 200:
        med = np.median(bgr.reshape(-1, 3)[on], axis=0).astype(np.float32) + 1.0
        gain = np.clip(med.mean() / med, 0.6, 1.7)
        bgr = np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1].ravel(), hsv[..., 2].ravel()
    ref = val[on] if on.sum() > 50 else val[floor]
    v_thr = max(p["v_min"], (float(np.median(ref)) if ref.size else 0.0) + p["v_rel"])
    line = floor & (val >= v_thr) & (sat <= p["s_max"])
    k = p.get("local_px", 0)
    if k:                       # brighter than the floor right around it (lamp pools light up whole areas, lines are strokes)
        v2 = hsv[..., 2]
        local = cv2.morphologyEx(v2, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        line = floor & (val >= p["v_min"]) & (local.ravel() >= p["v_rel"]) & (sat <= p["s_max"])
    if track_near is not None:
        line &= track_near
    # track lines are long strokes in the image; bright specks of floor texture are not
    if line.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(line.reshape(h, w).astype(np.uint8), connectivity=8)
        long_ = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= p["min_len_px"]
        long_[0] = False
        # ... and thin on the floor (tape ~5 cm); a lamp's glare on a shiny floor is a wide bright blob
        max_w = p.get("max_width_m", 0.10)
        if max_w and n > 1:
            img = cv2.morphologyEx(line.reshape(h, w).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            dt = cv2.distanceTransform(img, cv2.DIST_L2, 3)             # px to the nearest non-line pixel (grain holes filled)
            Pg = P.reshape(h, w, 3)
            mpp = np.full((h, w), np.inf, np.float32)                   # floor meters per image pixel (along the row)
            with np.errstate(invalid="ignore"):
                mpp[:, :-1] = np.linalg.norm(Pg[:, 1:, :2] - Pg[:, :-1, :2], axis=2)
            with np.errstate(invalid="ignore"):
                width_m = np.nan_to_num(2.0 * dt * mpp, nan=np.inf)
            for k in np.nonzero(long_)[0]:
                m = lab == k
                if np.percentile(width_m[m], p.get("width_pct", 90)) > max_w:   # most of it wider than tape: not a line
                    long_[k] = False
                    continue
                q = Pg[m][:, :2]                                         # long on the floor too (pixels near the
                q = q[np.isfinite(q).all(1)]                              # bumper cover very little floor)
                if len(q) < 2 or np.linalg.norm(q.max(0) - q.min(0)) < p.get("min_len_m", 0.3):
                    long_[k] = False
                    continue
                # cut by the image bottom: the bottom edge makes a wide blob look thin; a line crosses it narrowly
                bot = st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] - 1
                if bot >= h - 2:
                    cols = np.nonzero(img[bot] & (lab[bot] == k))[0]
                    if len(cols) > 1:
                        q = Pg[bot, cols, :2]
                        if np.isfinite(q).all() and np.linalg.norm(q.max(0) - q.min(0)) > 1.2 * max_w:
                            long_[k] = False
        line = long_[lab].ravel()
    return {"P": P, "floor": floor, "line": line, "track": track, "track_near": track_near, "v_thr": v_thr}
