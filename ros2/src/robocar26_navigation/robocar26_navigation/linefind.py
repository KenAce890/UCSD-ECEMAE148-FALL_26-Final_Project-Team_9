"""
Per-frame vision for the costmap, without ROS (so it can be tested on its own):
floor point of every pixel, which pixels are clear floor, which are white track lines, the track mask.
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree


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


_GEO = {}


def _geometry(rays, t, plane, p, h, w):
    """Floor point of every pixel, the pixels that can be floor in range, the first such image row, and floor meters
    per pixel. Depends only on the floor plane (updated ~1x a second) and the camera mount: cached between frames
    (it was a third of the per-frame time on the Nano)."""
    key = (rays.ctypes.data, rays.shape, h, w, tuple(np.round(np.asarray(plane, float), 4)),
           tuple(np.round(np.asarray(t, float), 4)), p["bumper_x"], p["max_range"])
    g = _GEO.get("g")
    if g is not None and g[0] == key:
        return g[1]
    a, b, c = plane
    d = rays
    den = d[:, 2] - a * d[:, 0] - b * d[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (c + a * t[0] + b * t[1] - t[2]) / den
        P = t + d * s[:, None]
        floor = (s > 0.05) & np.isfinite(s) & (P[:, 0] - p["bumper_x"] < p["max_range"]) & \
            (P[:, 0] > p["bumper_x"] - 0.3) & (np.abs(P[:, 1]) < 3.0)
    rows = np.nonzero(floor.reshape(h, w).any(1))[0]
    r0 = int(rows[0]) if len(rows) else h - 1
    Pg = P.reshape(h, w, 3)
    mpp = np.full((h, w), np.inf, np.float32)                   # floor meters per image pixel (along the row)
    with np.errstate(invalid="ignore"):
        mpp[:, :-1] = np.nan_to_num(np.linalg.norm(Pg[:, 1:, :2] - Pg[:, :-1, :2], axis=2), nan=np.inf)
    val = {"s": s, "P": P, "floor": floor, "r0": r0, "mpp": mpp}
    _GEO["g"] = (key, val)
    return val


def floor_lines(bgr, depth_mm, inst, ids, rays, t, plane, p):
    """
    bgr: color at w x h (already scaled), depth_mm: aligned depth (any size) or None, inst: model instance image
    (any size) or None, ids: {"racetrack": [...], "obstacle": [...], "person": [...]}; rays from pixel_rays;
    t: camera position in base_link; plane (a, b, c): floor z = a x + b y + c in base_link; p: settings dict.
    Returns dict: P (floor point per pixel, base_link), floor (clear floor pixels), line, track (or None), track_near.
    The color work runs only on the image rows that can show floor in range (below the horizon): about half.
    """
    h, w = bgr.shape[:2]
    G = _geometry(rays, t, plane, p, h, w)
    s, P = G["s"], G["P"]
    floor = G["floor"].copy()
    # the rows that can be floor, plus a margin so the filters below (31 px window) see the same neighbors as on the
    # whole image
    r0 = max(0, G["r0"] - 16)
    off, hc = r0 * w, h - r0
    standing = None                                # pixels (rows r0:) on something standing above the floor
    if depth_mm is not None:                       # something standing in front of the floor there: not floor
        z = cv2.resize(depth_mm, (w, h), interpolation=cv2.INTER_NEAREST)[r0:].ravel().astype(np.float32) / 1000.0
        if p.get("floor_height_test", True):
            # by HEIGHT above the floor plane, not by distance: the camera is 0.24 m up, so the floor 3 m ahead is
            # seen at ~4.5 deg and 1 deg of body pitch/roll (2-4 deg in corners) moves its distance ~20 %: the old
            # "10 % closer than the plane" test then rejected the whole floor (no lines, the planner lost the track).
            # A measured point counts as standing only if it is this high above the plane (more allowed far away).
            a, b, c = plane
            Pm = t + rays[off:] * z[:, None]
            hgt = Pm[:, 2] - (a * Pm[:, 0] + b * Pm[:, 1] + c)
            lim = np.maximum(p.get("floor_obj_h", 0.05), p.get("floor_obj_h_per_m", 0.04) * np.hypot(Pm[:, 0], Pm[:, 1]))
            standing = (z > 0) & (hgt > lim)
        else:
            standing = (z > 0) & (z < 0.9 * s[off:] - 0.03)
        floor[off:] &= ~standing
    track = track_near = None
    obj_near = None                                # rows r0: pixels on or next to a model obstacle / person
    if inst is not None:
        im = cv2.resize(inst, (w, h), interpolation=cv2.INTER_NEAREST)
        if ids.get("racetrack"):
            tm = np.isin(im, ids["racetrack"]).astype(np.uint8)
            k = 2 * p["track_dilate"] + 1
            track = tm.ravel() > 0
            track_near = cv2.dilate(tm, np.ones((k, k), np.uint8)).ravel() > 0
        bad = ids.get("obstacle", []) + ids.get("person", [])
        if bad:
            om = np.isin(im[r0:], bad)
            floor[off:] &= ~om.ravel()
            kp = p.get("y_obj_margin_px", 0)
            if kp > 0:      # the mask (256x416, scaled) misses the object's thin bottom edge by a few pixels
                obj_near = cv2.dilate(om.astype(np.uint8), np.ones((2 * kp + 1, 2 * kp + 1), np.uint8)).ravel() > 0
    fl = floor[off:]
    on = fl & track[off:] if track is not None else fl
    bgr = bgr[r0:]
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
    ref = val[on] if on.sum() > 50 else val[fl]
    v_thr = max(p["v_min"], (float(np.median(ref)) if ref.size else 0.0) + p["v_rel"])
    # dark floor (night, lamps): white paint is dim too. Courtyard 2026-12-08 night: floor V 23-66, the lines 88-105,
    # under the fixed 120 -> 39 of 69 frames before the "lines lost" reversals had no line at all. So the floor's own
    # brightness sets the bar there: floor + v_dark_above, between v_min_dark and v_min. Dawn/day floors (V >= 85) give
    # v_min as before; lowering it for daylight took curbs, seams and pole bases as lines.
    v_min, v_rel = p["v_min"], p["v_rel"]
    if p.get("v_min_dark", v_min) < v_min and ref.size:
        fm = float(np.median(ref))
        v_min = float(np.clip(fm + p.get("v_dark_above", 35), p["v_min_dark"], v_min))
        v_rel = float(np.clip(20 + 0.5 * fm, p.get("v_rel_dark", v_rel), v_rel))
    k = p.get("local_px", 0)
    if k:                       # brighter than the floor right around it (lamp pools light up whole areas, lines are strokes)
        local = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
        line = fl & (val >= v_min) & (local.ravel() >= v_rel) & (sat <= p["s_max"])
    else:
        line = fl & (val >= v_thr) & (sat <= p["s_max"])
    # (the model's track mask gates the lines further down: only when no yellow center line is in view)
    # track lines are long strokes in the image; bright specks of floor texture are not
    Pc = P[off:]
    if line.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(line.reshape(hc, w).astype(np.uint8), connectivity=8)
        long_ = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= p["min_len_px"]
        long_[0] = False
        # ... and thin on the floor (tape ~5 cm); a lamp's glare on a shiny floor is a wide bright blob
        max_w = p.get("max_width_m", 0.10)
        if max_w and n > 1 and long_.any():
            img = cv2.morphologyEx(line.reshape(hc, w).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            dt = cv2.distanceTransform(img, cv2.DIST_L2, 3)             # px to the nearest non-line pixel (grain holes filled)
            Pg = Pc.reshape(hc, w, 3)
            with np.errstate(invalid="ignore"):                         # 0 x inf off the lines: not used
                width_m = 2.0 * dt * G["mpp"][r0:]
            for k in np.nonzero(long_)[0]:
                x0, y0, ww, hh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
                m = lab[y0:y0 + hh, x0:x0 + ww] == k                    # the component, within its box
                if np.percentile(width_m[y0:y0 + hh, x0:x0 + ww][m], p.get("width_pct", 90)) > max_w:
                    long_[k] = False                                     # most of it wider than tape: not a line
                    continue
                q = Pg[y0:y0 + hh, x0:x0 + ww][m][:, :2]                 # long on the floor too (pixels near the
                q = q[np.isfinite(q).all(1)]                              # bumper cover very little floor)
                if len(q) < 2 or np.linalg.norm(q.max(0) - q.min(0)) < p.get("min_len_m", 0.3):
                    long_[k] = False
                    continue
                # cut by the image bottom: the bottom edge makes a wide blob look thin; a line crosses it narrowly
                bot = y0 + hh - 1
                if bot >= hc - 2:
                    cols = np.nonzero(img[bot] & (lab[bot] == k))[0]
                    if len(cols) > 1:
                        q = Pg[bot, cols, :2]
                        if np.isfinite(q).all() and np.linalg.norm(q.max(0) - q.min(0)) > 1.2 * max_w:
                            long_[k] = False
        line = long_[lab].ravel()
    yellow = np.zeros_like(line)
    paired = False
    if p.get("yellow_pair", True):
        line, yellow, paired = pair_with_yellow(hsv, Pc, fl, line, hc, w, p, standing, obj_near)
    full_line = np.zeros(h * w, bool)
    full_line[off:] = line
    full_yellow = np.zeros(h * w, bool)
    full_yellow[off:] = yellow
    if not paired and track_near is not None:     # no yellow to judge by: only lines near the model's track mask
        full_line &= track_near
    return {"P": P, "floor": floor, "line": full_line, "track": track, "track_near": track_near, "v_thr": v_thr,
            "yellow": full_yellow}


def yellow_edges(P, yellow, h, w, half, step=0.05, extend=0.4, max_gap=0.7, max_start=1.5, max_turn_deg=60.0,
                 min_elong=2.0, max_axis_deg=45.0, max_dash_len=0.6, max_dash_w=0.25, lines_xy=None, near_line=0.25,
                 min_dash_len=0.05, min_single_len=0.15, stats=None):
    """Where the two track edges should be, from the yellow center dashes alone: the dashes are chained into the
    center line (nearest dash first; a gap > max_gap or a kink > max_turn_deg ends the chain), and the edges are
    `half` (half the track width) to its left and right, at right angles to it (so they bend with it in a curve),
    from the first dash to `extend` past the last. One dash in view: its own long axis gives the direction, only if
    it is at least `min_elong` times as long as wide (a dash cut off at the image edge or seen as a blob is about square,
    its long axis can point across the road: the 2D courtyard sim, 2026-12-09, had virtual lines across the road there).
    The next dash in the chain must lie along a dash's own long axis (within `max_axis_deg`, for dashes at least
    `min_elong` long): a yellowish blob beside the center line (lamp light on a white line) is not linked across the road.
    For the faded-line case (courtyard U-turn at night, 2026-12-08: dashes kept in 92% of the real U-turn frames,
    3+ in 84%, out to ~1.8 m; the white lines dim). P: floor point per pixel (base_link), yellow: kept dash pixels.
    A "dash" longer than `max_dash_len` or wider than `max_dash_w` (m) is not paint: the border of orange-brown
    ground beside the track (the stadium sim's carpet; brick, mulch, soil in the courtyard) is more saturated than the
    gray track and in the yellow hue range, one long stripe along the track: chained as a center line it put a
    virtual line in the middle of the track (Nano stadium sim 2026-12-09: 9/13, blocked 235 of 291 updates).
    The same ground can also leave a thin dash-sized sliver right along a white line (more saturated than the track
    beside it): a "dash" within `near_line` (m) of a white line pixel (`lines_xy`, (K, 2) base_link) is not one; the
    real center dashes are ~0.56 m from either line. (Also lamp light on a white line.)
    Specks shorter than `min_dash_len` are dropped; one dash alone sets the direction only if at least `min_single_len`
    long (a 5-11 cm speck of that ground border, 2 cm wide, passed `min_elong` and made a virtual line, same sim).
    `stats` (dict), if given, gets the kept and rejected dash sizes.
    Returns ((N, 2) left-edge points, (M, 2) right-edge points) in base_link, or None."""
    if yellow is None or not yellow.any():
        return None
    n, lab = cv2.connectedComponents(yellow.reshape(h, w).astype(np.uint8), connectivity=8)
    labs = lab.ravel()
    dashes = []
    for k in range(1, n):
        q = P[labs == k][:, :2]
        q = q[np.isfinite(q).all(1)]
        if len(q) < 4:
            continue
        c = q.mean(0)
        ev, evec = np.linalg.eigh(np.cov((q - c).T))
        el = float(np.sqrt(max(ev[-1], 0.0) / max(ev[0], 1e-12)))
        d = evec[:, -1]
        a, b = (q - c) @ d, (q - c) @ evec[:, 0]
        ln, wd = float(np.percentile(a, 95) - np.percentile(a, 5)), float(np.percentile(b, 95) - np.percentile(b, 5))
        by_line = False
        if lines_xy is not None and len(lines_xy):
            dl = np.hypot(lines_xy[:, None, 0] - q[None, ::max(1, len(q) // 50), 0], lines_xy[:, None, 1] - q[None, ::max(1, len(q) // 50), 1])
            by_line = bool(np.isfinite(dl).any()) and float(np.nanmin(dl)) < near_line
        if ln > max_dash_len or wd > max_dash_w or by_line or ln < min_dash_len:
            if stats is not None:
                stats.setdefault("rejected", []).append((round(ln, 2), round(wd, 2)) + (("by line",) if by_line else ()))
            continue
        if stats is not None:
            stats.setdefault("kept", []).append((round(ln, 2), round(wd, 2)))
        if d @ c < 0:                                   # pointing away from the car
            d = -d
        dashes.append((c, d, el, ln))
    if not dashes:
        return None
    dashes.sort(key=lambda cd: float(np.hypot(*cd[0])))
    lens = [x[3] for x in dashes]
    dashes = [x[:3] for x in dashes]
    if np.hypot(*dashes[0][0]) > max_start:
        return None
    chain = [dashes[0]]
    for c, d, e in dashes[1:]:
        pc, pd, pe = chain[-1]
        g = c - pc
        gl = float(np.hypot(*g))
        if gl > max_gap:
            break
        if len(chain) > 1:
            prev = pc - chain[-2][0]
            cosang = float(prev @ g / max(1e-6, np.hypot(*prev) * gl))
            if cosang < np.cos(np.radians(max_turn_deg)):
                break
        if any(ee >= min_elong and abs(float(dd @ g)) < gl * np.cos(np.radians(max_axis_deg)) for dd, ee in ((pd, pe), (d, e))):
            break
        chain.append((c, d, e))
    C = np.array([c for c, _, _ in chain])
    if len(C) == 1:
        if chain[0][2] < min_elong or lens[0] < min_single_len:
            if stats is not None:                       # one dash in view, too short or round to set the direction
                stats["single_rejected"] = stats.get("single_rejected", 0) + 1
            return None
        T = np.array([chain[0][1]])
    else:                                               # tangent at each dash from its neighbors in the chain
        T = np.gradient(C, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
    # center line samples: back half a dash before the first, along the chain, `extend` past the last
    pts, tans = [C[0] - T[0] * 0.15], [T[0]]
    for i in range(len(C) - 1):
        m = max(2, int(np.hypot(*(C[i + 1] - C[i])) / step))
        for a in np.linspace(0, 1, m, endpoint=False):
            t = (1 - a) * T[i] + a * T[i + 1]
            pts.append((1 - a) * C[i] + a * C[i + 1]); tans.append(t / max(1e-6, np.hypot(*t)))
    for a in np.arange(0, extend + 1e-6, step):
        pts.append(C[-1] + T[-1] * a); tans.append(T[-1])
    pts, tans = np.array(pts), np.array(tans)
    nrm = np.stack([-tans[:, 1], tans[:, 0]], 1)        # left of the direction of travel
    return pts + half * nrm, pts - half * nrm


def pair_with_yellow(hsv, P, floor, line, h, w, p, standing=None, obj_near=None):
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
    colr = (hue >= p.get("y_h_min", 12)) & (hue <= p.get("y_h_max", 40)) & \
        (s_top >= p.get("y_s_above", 35)) & (sat >= p.get("y_s_min", 60)) & (val >= p.get("y_v_min", 60))
    yel = floor & colr
    if standing is not None and p.get("y_drop_standing", True) and yel.any():
        # a yellow(-green) object standing on the floor is not paint: the green chair (hue 30-46, dataset2 2026-12-07)
        # passes the color test, and its feet, on the floor, passed as dashes; the virtual edge 0.61 m from them then
        # closed the open side of the lane (Isaac 2026-12-09: stuck at the chair on lap 1). Its paint-colored pixels
        # run on up the object (depth: standing); a dash's are all floor. Blobs of the color with this many standing
        # pixels (or 20 % of their floor ones) are dropped.
        n0, lab0 = cv2.connectedComponents(colr.reshape(h, w).astype(np.uint8), connectivity=8)
        l0 = lab0.ravel()
        up = np.bincount(l0[colr & standing], minlength=n0)
        onf = np.bincount(l0[yel], minlength=n0)
        obj = up >= np.maximum(p.get("y_standing_px", 15), 0.2 * onf)
        obj[0] = False
        yel &= ~obj[l0]
    if obj_near is not None:
        # paint-colored pixels touching a model obstacle / person are its bottom edge, not a dash (the green chair's
        # legs and lower slats, Isaac 2026-12-09); a dash under a cone only loses the bit next to the cone
        yel &= ~obj_near
    if not yel.any():
        return line, yel, False
    # dashes: pieces 6-90 cm long and at most 20 cm wide on the floor (cones and chairs are masked out as objects)
    n, lab, st, _ = cv2.connectedComponentsWithStats(yel.reshape(h, w).astype(np.uint8), connectivity=8)
    # every blob's spread on the floor at once (per-label sums -> 2x2 covariance -> its two eigenvalues)
    labs = lab.ravel()
    sel = (labs > 0) & np.isfinite(P[:, 0]) & np.isfinite(P[:, 1])
    L, X, Y_ = labs[sel], P[sel, 0], P[sel, 1]
    cnt = np.bincount(L, minlength=n).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = np.bincount(L, X, n) / cnt, np.bincount(L, Y_, n) / cnt
        sxx = np.bincount(L, X * X, n) / cnt - mx * mx
        syy = np.bincount(L, Y_ * Y_, n) / cnt - my * my
        sxy = np.bincount(L, X * Y_, n) / cnt - mx * my
        tr, det = sxx + syy, sxx * syy - sxy * sxy
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
        long_ax = np.sqrt(np.maximum(tr / 2 + disc, 0)) * 4                      # ~full extent along the 2 axes
        short_ax = np.sqrt(np.maximum(tr / 2 - disc, 0)) * 4
    keep = (st[:, cv2.CC_STAT_AREA] >= p.get("y_min_px", 4)) & (cnt >= 2) & \
        (long_ax >= p.get("y_dash_min_m", 0.06)) & (long_ax <= p.get("y_dash_max_m", 0.9)) & \
        (short_ax <= p.get("y_dash_width_m", 0.2))
    keep[0] = False
    Pg = P.reshape(h, w, 3)
    yel = keep[lab].ravel()
    Y = P[yel][:, :2]
    Y = Y[np.isfinite(Y).all(1)]
    if len(Y) < p.get("y_min_points", 8):
        return line, yel, False
    if not line.any():
        return line, yel, True
    if len(Y) > 400:
        Y = Y[np.linspace(0, len(Y) - 1, 400).astype(int)]
    ytree = cKDTree(Y)
    half = p.get("track_width_m", 1.13) / 2
    hi = half + p.get("y_pair_tol_m", 0.22) + 0.08
    n, lab, st, _ = cv2.connectedComponentsWithStats(line.reshape(h, w).astype(np.uint8), connectivity=8)
    ok = np.zeros(n, bool)
    rng = np.random.default_rng(0)
    for k in range(1, n):
        x0, y0, ww, hh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
        q = Pg[y0:y0 + hh, x0:x0 + ww][lab[y0:y0 + hh, x0:x0 + ww] == k][:, :2]
        q = q[np.isfinite(q).all(1)]
        if len(q) == 0:
            continue
        if len(q) > 200:
            q = q[rng.choice(len(q), 200, replace=False)]
        d = ytree.query(q)[0]                    # each line point to the nearest dash
        near = d <= hi + 0.6                     # judge the part of the stroke that has dashes beside it (a long edge
        if near.sum() < 5:                       # also reaches past the last dash in view); no dash anywhere near it:
            continue                             # other paint, not this track's edge
        dd = d[near]
        # runs over the yellow (a crossing or a marking, not an edge): much of the yellow in view lies on it, and much
        # of it lies on the yellow - a yellowish speck on a real edge line is neither
        crosses = (dd < 0.15).mean() > 0.2 and (cKDTree(q).query(Y)[0] < 0.12).mean() > 0.3
        # an edge of this track is at most ~half a track width from the center dashes; closer is fine (curves,
        # stray yellow-lit specks), farther is another lane's paint
        ok[k] = (not crosses) and (dd <= hi).mean() >= p.get("y_pair_frac", 0.5)
    return ok[lab].ravel(), yel, True
