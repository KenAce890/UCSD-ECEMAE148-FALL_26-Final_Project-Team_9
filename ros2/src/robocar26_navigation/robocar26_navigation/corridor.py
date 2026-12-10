"""
Track corridor for the planner, without ROS (so it can be tested on its own).
A reference path is grown forward from the car in ds steps; at each step the white lines (walls) left and right
are looked up across the path, the path bends toward the middle between them, and the free stretch where the
car's center may be (costmap < 99) gives the MPC's left/right bounds. See planner_node.py.
"""
import math
import time

import numpy as np


def runs(mask):
    """contiguous True stretches of a 1D mask -> list of (start, end) indices (end inclusive)."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


class GridView:
    def __init__(self, msg):
        self.res = msg.info.resolution
        self.ox, self.oy = msg.info.origin.position.x, msg.info.origin.position.y
        self.w, self.h = msg.info.width, msg.info.height
        self.data = np.frombuffer(bytes(msg.data), np.int8).reshape(self.h, self.w) if not isinstance(msg.data, np.ndarray) \
            else np.asarray(msg.data, np.int8).reshape(self.h, self.w)
        self.stamp = msg.header.stamp

    def sample(self, x, y, outside=-1):
        i = np.floor((x - self.ox) / self.res).astype(np.int64)
        j = np.floor((y - self.oy) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.w) & (j >= 0) & (j < self.h)
        out = np.full(x.shape, outside, np.int16)
        out[ok] = self.data[j[ok], i[ok]]
        return out



class Corridor:
    def __init__(self, n=25, ds=0.1, scan_w=1.2, track_w=1.13, center_gain=0.6, keep_middle=0.08, wheelbase=0.33, max_steer=0.33,
                 one_line_bound=-1.0):
        self.n, self.ds, self.scan_w, self.track_w = n, ds, scan_w, track_w
        # only one line found across the path: the car's center stays within track width - this of it (< 0: no bound).
        # The other line can be missing where it is: faint at night, in an obstacle's shadow or hidden by it. Unbounded,
        # the "free" floor past it counted as corridor: around the outside of a chair on the line and off the track
        # (Isaac 2026-12-09, dataset2 layout). See planner_node one_line_bound_m.
        self.one_line_bound = one_line_bound
        self.center_gain, self.keep_middle, self.L, self.max_steer = center_gain, keep_middle, wheelbase, max_steer
        self.side, self.side_t = 0, 0.0

    def build(self, walls, cost, x0, y0, yaw0):
        self.walls, self.cost = walls, cost
        N, ds = self.n, self.ds
        offs = np.arange(-self.scan_w, self.scan_w + 1e-6, self.cost.res / 2)
        px, py, ph = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1)
        lb, ub, yref = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1)
        px[0], py[0], ph[0] = x0, y0, yaw0
        blocked_at, walls_seen, prev = None, 0, 0.0
        last_lo = last_hi = None
        k_lim = 0.8 * math.tan(self.max_steer) / self.L * ds
        side_votes = []
        for k in range(N + 1):
            h = ph[k]
            nx, ny = -math.sin(h), math.cos(h)
            sx, sy = px[k] + offs * nx, py[k] + offs * ny
            wall = self.walls.sample(sx, sy) >= 100
            free = (self.cost.sample(sx, sy) < 99)
            left = offs[(offs > 0) & wall]
            right = offs[(offs < 0) & wall]
            lw = left.min() if left.size else None
            rw = right.max() if right.size else None
            if lw is not None and rw is not None and 0.4 < lw - rw < 2.0:
                self.track_w = 0.98 * self.track_w + 0.02 * (lw - rw)
            if lw is not None or rw is not None:
                walls_seen += 1
            c = ((lw + rw) / 2 if lw is not None and rw is not None else
                 lw - self.track_w / 2 if lw is not None else rw + self.track_w / 2 if rw is not None else 0.0)
            # free stretch across the path, between the walls
            inside = free & (offs < (lw if lw is not None else np.inf)) & (offs > (rw if rw is not None else -np.inf))
            if self.one_line_bound >= 0:
                # edges for the car's center: a line seen, or track width from the one seen, or (none in this row) the
                # last row's, so a gap in the paint (dash gaps, shadow, hidden by an object) doesn't open the corridor
                lo_b = rw if rw is not None else (lw - self.track_w + self.one_line_bound if lw is not None else last_lo)
                hi_b = lw if lw is not None else (rw + self.track_w - self.one_line_bound if rw is not None else last_hi)
                if lo_b is not None:
                    inside &= offs > lo_b
                if hi_b is not None:
                    inside &= offs < hi_b
                last_lo, last_hi = lo_b, hi_b
            rs = [(offs[a], offs[b]) for a, b in runs(inside) if offs[b] - offs[a] >= 0.0]
            if k < 3:                                  # under the car: it is where it is
                lb[k], ub[k] = -0.3, 0.3
                yref[k] = 0.0
            elif not rs:
                if blocked_at is None:
                    blocked_at = k * ds
                lb[k], ub[k] = lb[k - 1], ub[k - 1]
                yref[k] = yref[k - 1]
            else:
                contains = [r for r in rs if r[0] - 1e-6 <= prev <= r[1] + 1e-6]
                if contains:
                    lo, hi = contains[0]
                else:                                  # path blocked here: pick a side (sticky)
                    def score(r):
                        mid = (r[0] + r[1]) / 2
                        s = abs(mid - prev) - 0.5 * (r[1] - r[0])
                        if self.side and np.sign(mid - prev) == self.side:
                            s -= 1.0
                        return s
                    lo, hi = min(rs, key=score)
                    side_votes.append(np.sign((lo + hi) / 2 - prev))
                lb[k], ub[k] = lo, hi
                m = min(self.keep_middle, (hi - lo) / 2)
                yref[k] = float(np.clip(c if lo <= c <= hi else (lo + hi) / 2, lo + m, hi - m))
                prev = yref[k]
            if k < N:
                h_des = h + math.atan2(c, self.center_gain)
                dh = float(np.clip(0.5 * (h_des - h), -k_lim, k_lim))
                ph[k + 1] = h + dh
                px[k + 1] = px[k] + ds * math.cos(h + dh / 2)
                py[k + 1] = py[k] + ds * math.sin(h + dh / 2)
        if side_votes:
            self.side, self.side_t = int(np.sign(sum(side_votes))) or self.side, time.monotonic()
        elif time.monotonic() - self.side_t > 2.0:
            self.side = 0
        kappa = np.diff(ph) / ds
        return px, py, ph, kappa, lb, ub, yref, blocked_at, walls_seen

