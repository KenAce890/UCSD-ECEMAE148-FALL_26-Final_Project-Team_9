"""Sim depth: drop points that float in the air (no support below them down to the floor).

The splat renderer's depth for faintly covered pixels (tree tops, building edges, far background) is far too
close - roughly the true distance times the little opacity there - so stereo "points" appeared 0.4-0.7 m ahead,
20-50 cm up, on the facades and trees (probe13b, 2026-12-08: the costmap boxed the car in on an open straight).
Real depth has none of that (dataset1: median 0 close points above 20 cm per frame; sim 56-248).
A real thing at distance d stands on the floor: the image column below it reads about d down to the row where
the floor itself is d away. A floating point has the floor or a wall far behind it below. Checked at 4 rows in
between; more than one clearly farther (> 1.25 d + 0.1 m) = no support -> the point is dropped (depth 0, like a
stereo failure). Pixels on the floor are untouched (nothing to support)."""
import numpy as np


class DepthSupport:
    def __init__(self, K, H, W, cam_z, cam_pitch, max_d=4.0, min_h=0.06):
        v, u = np.mgrid[0:H, 0:W]
        self.vv, self.uu = v, u
        self.yn = (v - K[1, 2]) / K[1, 1]
        self.cp, self.sp = np.cos(cam_pitch), np.sin(cam_pitch)
        self.cam_z, self.fy, self.cy, self.H = cam_z, K[1, 1], K[1, 2], H
        self.max_d, self.min_h = max_d, min_h
        self.den = self.yn * self.cp + self.sp               # floor: depth = cam_z / den (pinhole depth, z along the axis)

    def __call__(self, d):
        """d: pinhole depth (m, 0/inf = none). Returns (d with floating points set to 0, count dropped)."""
        ok = np.isfinite(d) & (d > 0.05) & (d < self.max_d)
        h = self.cam_z - d * self.den                        # height above the floor plane
        cand = ok & (h > self.min_h)
        if not cand.any():
            return d, 0
        cv, cu, cd = self.vv[cand], self.uu[cand], d[cand]
        # the row where the floor is cd away (below the point: larger v)
        yn_f = (self.cam_z / cd - self.sp) / self.cp
        vf = np.clip(np.round(self.cy + self.fy * yn_f), 0, self.H - 1).astype(np.int64)
        vf = np.maximum(vf, cv)
        against = np.zeros(len(cv), np.int8)
        for k in (0.25, 0.5, 0.75, 1.0):
            r = np.minimum(self.H - 1, np.round(cv + k * (vf - cv)).astype(np.int64))
            dr = d[r, cu]
            against += (np.isfinite(dr) & (dr > 1.25 * cd + 0.1)).astype(np.int8)
        bad = against >= 2
        out = d.copy()
        out[cv[bad], cu[bad]] = 0.0
        return out, int(bad.sum())
