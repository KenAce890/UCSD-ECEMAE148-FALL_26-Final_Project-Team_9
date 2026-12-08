"""
Per-frame vision for the costmap, without ROS (so it can be tested on its own):
floor point of every pixel, which pixels are clear floor, which are white track lines, the track mask.
"""
import cv2
import numpy as np


def pixel_rays(K, full_wh, w, h, R, D=None):
    """rays (optical z = 1) of a w x h image scaled from the full camera image, turned into base_link.
    D: the lens distortion (camera_info.d). The OAK-D Pro W's 126 deg lens bends the image edges a lot
    (rational model k1 0.71 / k4 1.05): without it, lines near the image sides land 15-20 % off on the floor."""
    sx = full_wh[0] / w
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u, v = np.meshgrid((np.arange(w) + 0.5) * sx - 0.5, (np.arange(h) + 0.5) * sx - 0.5)
    if D is not None and np.abs(np.asarray(D, float)).max() > 1e-9:
        pts = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
        n = cv2.undistortPoints(pts, np.asarray(K, np.float64), np.asarray(D, np.float64)).reshape(-1, 2)
        ray = np.concatenate([n, np.ones((len(n), 1))], 1)
    else:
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
    sat_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].ravel()
    # white balance on the track surface (gray): under warm/cold lamps a white line is tinted, not "colorless"
    if p.get("white_balance", True) and on.sum() > 200:
        med = np.median(bgr.reshape(-1, 3)[on], axis=0).astype(np.float32) + 1.0
        gain = np.clip(med.mean() / med, 0.6, 1.7)
        bgr = np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if p.get("median_px", 3) > 1:   # concrete grain: single bright pixels glue a line to the floor around it, which
        hsv[..., 2] = cv2.medianBlur(hsv[..., 2], p.get("median_px", 3))   # then fails the width test in daylight
    sat, val = hsv[..., 1].ravel(), hsv[..., 2].ravel()
    # colorless before or after the balance: a line in shade is bluish (sky light) and the balance can push it over
    sat = np.minimum(sat, sat_raw)
    ref = val[on] if on.sum() > 50 else val[floor]
    v_thr = max(p["v_min"], (float(np.median(ref)) if ref.size else 0.0) + p["v_rel"])
    line = floor & (val >= v_thr) & (sat <= p["s_max"])
    k = p.get("local_px", 0)
    if k:                       # brighter than the floor right around it (lamp pools light up whole areas, lines are strokes)
        v2 = hsv[..., 2]
        local = cv2.morphologyEx(v2, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        line = floor & (val >= p["v_min"]) & (local.ravel() >= p["v_rel"]) & (sat <= p["s_max"])
    # (the model's track mask gates the lines further down: only when no yellow center line is in view)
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
    yellow = np.zeros_like(line)
    paired = False
    if p.get("yellow_pair", True):
        line, yellow, paired = pair_with_yellow(hsv, P, floor, line, h, w, p)
    if not paired and track_near is not None:     # no yellow to judge by: only lines near the model's track mask
        line &= track_near
    return {"P": P, "floor": floor, "line": line, "track": track, "track_near": track_near, "v_thr": v_thr,
            "yellow": yellow}


def pair_with_yellow(hsv, P, floor, line, h, w, p):
    """The track = two solid white lines with the yellow dashed center line between them. When yellow dashes are in
    view, a white stroke is a track edge only if dashes run alongside it at about half the track width (other white
    paint in the courtyard - other lanes, curves, markings - has no yellow center at that distance). No yellow in
    view (between dashes, or a track without one): all white strokes are kept, as before.
    Returns (line, yellow, paired): paired = yellow was in view and judged the lines."""
    hue, sat, val = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
    # yellow paint = yellow hue and clearly more saturated than the floor right around it (under warm night lamps
    # the whole floor is yellowish; a fixed saturation threshold either misses the dashes or takes the floor)
    k = p.get("y_local_px", 25)
    s_top = cv2.morphologyEx(hsv[..., 1], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))).ravel()
    yel = floor & (hue >= p.get("y_h_min", 12)) & (hue <= p.get("y_h_max", 40)) & \
        (s_top >= p.get("y_s_above", 35)) & (sat >= p.get("y_s_min", 60)) & (val >= p.get("y_v_min", 60))
    if not yel.any():
        return line, yel, False
    # dashes: pieces 6-90 cm long and at most 20 cm wide on the floor (cones and chairs are masked out as objects)
    n, lab, st, _ = cv2.connectedComponentsWithStats(yel.reshape(h, w).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    Pg = P.reshape(h, w, 3)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < p.get("y_min_px", 4):
            continue
        q = Pg[lab == k][:, :2]
        q = q[np.isfinite(q).all(1)]
        if len(q) < 2:
            continue
        c = q - q.mean(0)
        ev = np.sqrt(np.maximum(np.linalg.eigvalsh(c.T @ c / len(c)), 0)) * 4     # ~full extent along the 2 axes
        if p.get("y_dash_min_m", 0.06) <= ev[1] <= p.get("y_dash_max_m", 0.9) and ev[0] <= p.get("y_dash_width_m", 0.2):
            keep[k] = True
    yel = keep[lab].ravel()
    Y = P[yel][:, :2]
    Y = Y[np.isfinite(Y).all(1)]
    if len(Y) < p.get("y_min_points", 8):
        return line, yel, False
    if not line.any():
        return line, yel, True
    if len(Y) > 400:
        Y = Y[np.linspace(0, len(Y) - 1, 400).astype(int)]
    half = p.get("track_width_m", 1.13) / 2
    hi = half + p.get("y_pair_tol_m", 0.22) + 0.08
    n, lab, st, _ = cv2.connectedComponentsWithStats(line.reshape(h, w).astype(np.uint8), connectivity=8)
    ok = np.zeros(n, bool)
    rng = np.random.default_rng(0)
    for k in range(1, n):
        q = Pg[lab == k][:, :2]
        q = q[np.isfinite(q).all(1)]
        if len(q) == 0:
            continue
        if len(q) > 200:
            q = q[rng.choice(len(q), 200, replace=False)]
        dm = np.sqrt(((q[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
        d = dm.min(1)                            # each line point to the nearest dash
        near = d <= hi + 0.6                     # judge the part of the stroke that has dashes beside it (a long edge
        if near.sum() < 5:                       # also reaches past the last dash in view); no dash anywhere near it:
            continue                             # other paint, not this track's edge
        dd = d[near]
        # runs over the yellow (a crossing or a marking, not an edge): much of the yellow in view lies on it, and much
        # of it lies on the yellow - a yellowish speck on a real edge line is neither
        crosses = (dm.min(0) < 0.12).mean() > 0.3 and (dd < 0.15).mean() > 0.2
        # an edge of this track is at most ~half a track width from the center dashes; closer is fine (curves,
        # stray yellow-lit specks), farther is another lane's paint
        ok[k] = (not crosses) and (dd <= hi).mean() >= p.get("y_pair_frac", 0.5)
    return ok[lab].ravel(), yel, True
