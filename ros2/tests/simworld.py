"""
A small simulated world for the tests: a room (textured walls + floor), a stadium-shaped track with white edge
lines, and boxes (obstacles / people). Rendered by ray casting from the car's camera into the same images the OAK
node publishes: color (bgr8), aligned depth (16UC1 mm) and the model's masks (racetrack / obstacle / person).

    w = World(track=Track(a=1.5, r=1.2, half_width=0.45))
    w.boxes.append(Box((1.0, -0.1, 0), (1.15, 0.1, 0.25), "obstacle"))
    bgr, depth_mm, cls, box_id = w.render(x, y, yaw, cam)      # cam = Camera(...) from robot.yaml
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np

TRACK, OBSTACLE, PERSON = 1, 2, 3          # cls image values (0 = floor off the track / walls)


@dataclass
class Camera:
    w: int = 320
    h: int = 200
    fx: float = 142.0                      # 640x400 OAK color at half size: ~97° wide
    x: float = 0.292                       # mount in base_link (robot.yaml)
    y: float = 0.0
    z: float = 0.18
    pitch: float = 0.0                     # + = down

    @property
    def cx(self):
        return self.w / 2

    @property
    def cy(self):
        return self.h / 2


@dataclass
class Track:
    """stadium: straights along x at y = ±r from x = -a..a, half circles of radius r around (±a, 0)."""
    a: float = 1.5
    r: float = 1.2
    half_width: float = 0.45
    line_width: float = 0.05
    cx: float = 0.0
    cy: float = 0.0

    def dist_center(self, x, y):
        """distance of points to the centerline."""
        x, y = np.abs(x - self.cx), y - self.cy
        on_straight = x <= self.a
        return np.where(on_straight, np.abs(np.abs(y) - self.r), np.abs(np.hypot(x - self.a, y) - self.r))

    @property
    def length(self):
        return 4 * self.a + 2 * math.pi * self.r

    def pose(self, s, offset=0.0):
        """(x, y, yaw) at arc length s along the centerline, counter-clockwise from (0, -r); offset = left of it."""
        s = s % self.length
        a, r = self.a, self.r
        segs = [(a, "s0"), (math.pi * r, "c0"), (2 * a, "s1"), (math.pi * r, "c1"), (a, "s2")]
        for L, name in segs:
            if s <= L:
                break
            s -= L
        if name == "s0":
            x, y, yaw = s, -r, 0.0
        elif name == "c0":
            th = -math.pi / 2 + s / r
            x, y, yaw = a + r * math.cos(th), r * math.sin(th), th + math.pi / 2
        elif name == "s1":
            x, y, yaw = a - s, r, math.pi
        elif name == "c1":
            th = math.pi / 2 + s / r
            x, y, yaw = -a + r * math.cos(th), r * math.sin(th), th + math.pi / 2
        else:
            x, y, yaw = -a + s, -r, 0.0
        x, y = x - offset * math.sin(yaw), y + offset * math.cos(yaw)
        return x + self.cx, y + self.cy, math.atan2(math.sin(yaw), math.cos(yaw))

    def curvature(self, s):
        s = s % self.length
        a, r = self.a, self.r
        return 1.0 / r if (a < s <= a + math.pi * r) or (3 * a + math.pi * r < s <= 3 * a + 2 * math.pi * r) else 0.0


class PathTrack:
    """any closed track: a centerline polyline (x, y in m, counter-clockwise or not) and a constant width.
    Same interface as Track (pose, curvature, dist_center, length, half_width, line_width)."""

    def __init__(self, xy, half_width=0.7, line_width=0.05, res=0.01):
        xy = np.asarray(xy, float)
        seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
        self.s = np.r_[0.0, np.cumsum(seg)]
        self.xy = np.vstack([xy, xy[:1]])
        self.L = float(self.s[-1])
        tang = np.diff(self.xy, axis=0)
        self.yaw = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
        self.yaw = np.r_[self.yaw, self.yaw[-1] + (self.yaw[0] - self.yaw[-1] + math.pi) % (2 * math.pi) - math.pi]
        hd = np.r_[self.yaw[:-1]]
        self.kap = np.gradient(hd, self.s[:-1])
        self.half_width, self.line_width = half_width, line_width
        self.cx = self.cy = 0.0
        # distance field of the centerline (res m per pixel) for dist_center
        import cv2
        m = 2.0 + half_width
        self.x0, self.y1 = xy[:, 0].min() - m, xy[:, 1].max() + m
        w = int((xy[:, 0].max() + m - self.x0) / res) + 1
        h = int((self.y1 - (xy[:, 1].min() - m)) / res) + 1
        img = np.full((h, w), 255, np.uint8)
        pts = np.stack([(xy[:, 0] - self.x0) / res, (self.y1 - xy[:, 1]) / res], 1)
        cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], True, 0, 1, cv2.LINE_8, 4)
        self.df = cv2.distanceTransform(img, cv2.DIST_L2, 5) * res
        self.res = res
        # lamps (night sim): one every ~4 m along the centerline, as dense as the stadium sim's (the courtyard's
        # real lighting is unknown: night data will tell); 6 over 41.5 m left the lines dark between pools
        nl = max(6, int(round(self.L / 4.0)))
        self.lamp_points = [tuple(self.pose(k * self.L / nl, 0.0)[:2]) for k in range(nl)]

    @property
    def length(self):
        return self.L

    def pose(self, s, offset=0.0):
        s = s % self.L
        x = float(np.interp(s, self.s, self.xy[:, 0]))
        y = float(np.interp(s, self.s, self.xy[:, 1]))
        yaw = float(np.interp(s, self.s, self.yaw))
        x, y = x - offset * math.sin(yaw), y + offset * math.cos(yaw)
        return x, y, math.atan2(math.sin(yaw), math.cos(yaw))

    def curvature(self, s):
        return float(np.interp(s % self.L, self.s[:-1], self.kap))

    def arc_s(self, x, y):
        """distance along the centerline (m from s=0) of the centerline point nearest to each (x, y)"""
        if not hasattr(self, "_tree"):
            from scipy.spatial import cKDTree
            ss = np.arange(0.0, self.L, 0.01)
            self._ss = ss
            self._tree = cKDTree(np.stack([np.interp(ss, self.s, self.xy[:, 0]), np.interp(ss, self.s, self.xy[:, 1])], 1))
        return self._ss[self._tree.query(np.stack([np.ravel(x), np.ravel(y)], 1))[1]].reshape(np.shape(x))

    def dist_center(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        j = np.round((x - self.x0) / self.res).astype(int)
        i = np.round((self.y1 - y) / self.res).astype(int)
        ok = (i >= 0) & (i < self.df.shape[0]) & (j >= 0) & (j < self.df.shape[1])
        out = np.full(np.shape(x), 99.0)
        out[ok] = self.df[i[ok], j[ok]]
        return out


def courtyard(path=None):
    """the courtyard track (from the team's metric splat of it, tests/courtyard.npz): PathTrack + the boxes
    standing in for what's around it (planters, walls, benches), colored like the splat."""
    z = np.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "courtyard.npz"))
    tr = PathTrack(z["center"], half_width=float(z["half_width"]))
    boxes = [Box(tuple(lo), tuple(hi), "wall", 40 + k, tuple(int(c) for c in col))
             for k, (lo, hi, col) in enumerate(zip(z["box_lo"], z["box_hi"], z["box_bgr"]))]
    return tr, boxes, tuple(int(c) for c in z["floor_bgr"]), tuple(int(c) for c in z["track_bgr"])


@dataclass
class Box:
    lo: tuple
    hi: tuple
    kind: str = "wall"                     # wall / obstacle / person
    seed: int = 0
    color: tuple = None                    # bgr; None = by kind


@dataclass
class World:
    room: float = 7.0                      # square room, centered on the origin, walls 1 m high
    track: Track = None
    boxes: list = field(default_factory=list)
    night: dict = None                     # None = even daylight; see NIGHT below
    floor_bgr: tuple = None                # off-track floor color (None = brown carpet)
    track_bgr: tuple = None                # track surface color (None = gray)
    walls_on: bool = True                  # the room's 4 walls
    center_dashes: bool = False            # yellow dashed center line, like the courtyard track
    decoy_line_m: float = 0.0              # > 0: another white line this far outside the track's outer edge (other
                                           # paint; the model's track mask doesn't cover it)

    def __post_init__(self):
        self._nrng = np.random.default_rng(11)
        rng = np.random.default_rng(7)
        self.tex = rng.integers(0, 256, (512, 512)).astype(np.float32)   # blocky random texture: corners to track
        h, t = self.room / 2, 0.05
        self.walls = [Box((-h - t, -h - t, 0), (h + t, -h, 1.0), "wall", 1), Box((-h - t, h, 0), (h + t, h + t, 1.0), "wall", 2),
                      Box((-h - t, -h, 0), (-h, h, 1.0), "wall", 3), Box((h, -h, 0), (h + t, h, 1.0), "wall", 4)]
        if not self.walls_on:
            self.walls = []

    def texture(self, u, v, seed, block=0.04):
        i = (np.floor(u / block).astype(np.int64) + 97 * seed) % 512
        j = (np.floor(v / block).astype(np.int64) + 53 * seed) % 512
        return self.tex[i, j]

    @staticmethod
    def _screen_pixels(lo, hi, o, yaw, cam):
        """flat pixel indices of the image rectangle a box projects into; None if a corner is behind / at the
        camera (then test every pixel), empty if it's off screen."""
        cs = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]) - o
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        bx, by, bz = cy_ * cs[:, 0] + sy_ * cs[:, 1], -sy_ * cs[:, 0] + cy_ * cs[:, 1], cs[:, 2]
        cp, sp = math.cos(cam.pitch), math.sin(cam.pitch)
        bx, bz = cp * bx - sp * bz, sp * bx + cp * bz      # undo the pitch (render: pitched = R(p) level)
        zo = bx
        if (zo < 0.05).any():
            return None
        u, v = cam.cx + cam.fx * (-by) / zo, cam.cy + cam.fx * (-bz) / zo
        u0, u1 = max(int(math.floor(u.min())) - 1, 0), min(int(math.ceil(u.max())) + 1, cam.w - 1)
        v0, v1 = max(int(math.floor(v.min())) - 1, 0), min(int(math.ceil(v.max())) + 1, cam.h - 1)
        if u0 > u1 or v0 > v1:
            return np.zeros(0, int)
        return (np.arange(v0, v1 + 1)[:, None] * cam.w + np.arange(u0, u1 + 1)[None, :]).ravel()

    def render(self, x, y, yaw, cam: Camera, noise=0.0, rng=None):
        u, v = np.meshgrid(np.arange(cam.w), np.arange(cam.h))
        d_opt = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fx, np.ones_like(u, float)], -1).reshape(-1, 3)
        # optical (z fwd, x right, y down) -> camera body (x fwd, y left, z up), pitched down, then yawed into the world
        body = np.stack([d_opt[:, 2], -d_opt[:, 0], -d_opt[:, 1]], 1)
        cp, sp = math.cos(cam.pitch), math.sin(cam.pitch)
        body = np.stack([cp * body[:, 0] + sp * body[:, 2], body[:, 1], -sp * body[:, 0] + cp * body[:, 2]], 1)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        d = np.stack([cy_ * body[:, 0] - sy_ * body[:, 1], sy_ * body[:, 0] + cy_ * body[:, 1], body[:, 2]], 1)
        o = np.array([x + cy_ * cam.x - sy_ * cam.y, y + sy_ * cam.x + cy_ * cam.y, cam.z])

        n = len(d)
        t = np.full(n, np.inf)
        hit = np.full(n, -1)                               # -1 floor, else index into boxes
        down = d[:, 2] < -1e-9
        t[down] = -o[2] / d[down, 2]
        allb = self.walls + self.boxes
        for k, b in enumerate(allb):
            lo, hi = np.array(b.lo, float), np.array(b.hi, float)
            if k >= len(self.walls) and b.kind == "wall":   # scenery: skip what's beyond the depth range / behind
                cx_, cy_ = (lo[0] + hi[0]) / 2 - o[0], (lo[1] + hi[1]) / 2 - o[1]
                rad = 0.5 * math.hypot(hi[0] - lo[0], hi[1] - lo[1])
                if math.hypot(cx_, cy_) - rad > 9.0 or (cx_ * math.cos(yaw) + cy_ * math.sin(yaw)) < -rad - 0.5:
                    continue
            idx = self._screen_pixels(lo, hi, o, yaw, cam)  # only the pixels the box can cover (None = all)
            if idx is not None and len(idx) == 0:
                continue
            dd = d if idx is None else d[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                a1, a2 = (lo - o) / dd, (hi - o) / dd
            tn = np.nanmax(np.minimum(a1, a2), 1)
            tf = np.nanmin(np.maximum(a1, a2), 1)
            tt = t if idx is None else t[idx]
            m = (tn <= tf) & (tf > 0) & (tn > 0) & (tn < tt)
            if idx is None:
                t[m], hit[m] = tn[m], k
            else:
                t[idx[m]], hit[idx[m]] = tn[m], k
        with np.errstate(invalid="ignore"):
            p = o + d * t[:, None]
        gray = np.full(n, 0.0)
        bgr = np.zeros((n, 3), np.float32)
        cls = np.zeros(n, np.uint8)
        box_id = np.zeros(n, np.uint8)

        fl = (hit == -1) & np.isfinite(t)
        tx = self.texture(p[fl, 0], p[fl, 1], 0)
        fb = self.floor_bgr or (60, 80, 110)                                         # brown-ish carpet
        col = np.stack([fb[0] + 0.35 * tx, fb[1] + 0.35 * tx, fb[2] + 0.35 * tx], 1)
        if self.track is not None:
            dc = self.track.dist_center(p[fl, 0], p[fl, 1])
            on = dc <= self.track.half_width + self.track.line_width / 2
            line = np.abs(dc - self.track.half_width) <= self.track.line_width / 2
            tb = self.track_bgr or (85, 85, 85)
            col[on] = np.stack([tb[0] + 0.12 * tx, tb[1] + 0.12 * tx, tb[2] + 0.12 * tx], 1)[on]
            col[line] = 235
            if self.decoy_line_m > 0:                    # other paint, off the track, on half of the course
                dec = (np.abs(dc - self.track.half_width - self.decoy_line_m) <= self.track.line_width / 2) & (p[fl, 0] > 0)
                col[dec] = 235
            if self.center_dashes:                       # yellow dashes ~10 cm wide, 30 cm on / 30 cm off
                # 30 cm on / 30 cm off along the track (x + y alone gave one long dash or gap where the track runs
                # diagonally: on the courtyard curves a "dash" ran > 1 m, and a straight virtual line off it closed the road)
                dash = dc <= 0.05
                if dash.any():
                    pd = p[fl][dash]
                    sa = self.track.arc_s(pd[:, 0], pd[:, 1]) if hasattr(self.track, "arc_s") else pd[:, 0] + pd[:, 1]
                    dash[dash] = np.sin(2 * np.pi * sa / 0.6) > 0
                col[dash] = (40, 190, 225)               # bgr: paint yellow
            c = np.zeros(fl.sum(), np.uint8)
            c[on] = TRACK
            cls[fl] = c
        bgr[fl] = col
        for k, b in enumerate(allb):
            m = hit == k
            if not m.any():
                continue
            top = np.abs(p[m, 2] - b.hi[2]) < 1e-4
            tu = np.where(top, p[m, 0], p[m, 0] + p[m, 1])
            tv = np.where(top, p[m, 1], p[m, 2])
            tx = self.texture(tu, tv, b.seed + 11)
            base = b.color or {"wall": (170, 160, 150), "obstacle": (30, 120, 230), "person": (80, 60, 50)}[b.kind]
            bgr[m] = np.array(base) * 0.5 + 0.5 * tx[:, None]
            if b.kind != "wall":
                cls[m] = OBSTACLE if b.kind == "obstacle" else PERSON
                box_id[m] = k - len(self.walls) + 1
        if self.night:
            bgr = self.light(bgr, p, fl, o)
        z = t * d_opt[:, 2]                                 # optical z = depth
        if noise and rng is not None:
            z = z * (1 + noise * rng.standard_normal(n))
        z[~np.isfinite(z) | (z > 8.0) | (z < 0.15)] = 0
        hw = (cam.h, cam.w)
        return (np.clip(bgr, 0, 255).astype(np.uint8).reshape(cam.h, cam.w, 3), (z * 1000).astype(np.uint16).reshape(hw),
                cls.reshape(hw), box_id.reshape(hw))


# Night at a lit track: dark room, lamps over the track (pools of light, darker between them), warm light,
# glare spots on the floor under the lamps, and the camera's gain turned up (exposure is capped at 4 ms) -> grain.
NIGHT = {"ambient": 0.08, "lamp": 1.0, "height": 2.5, "spread": 1.3, "tint": (0.75, 0.95, 1.1),   # b, g, r
         "glare": 140.0, "glare_r": 0.12, "target": 95.0, "max_gain": 4.0, "noise_per_gain": 3.0}


def night_lamps(track):
    """4 lamps along the track: the middle of both ends and both straights."""
    return [(track.a + track.r * 0.3, 0.0), (-track.a - track.r * 0.3, 0.0), (0.0, track.r * 0.9), (0.0, -track.r * 0.9)]


def _light(self, bgr, p, fl, o):
    L = self.night
    lamps = L.get("lamps") or getattr(self.track, "lamp_points", None) or night_lamps(self.track)
    px, py = np.clip(np.nan_to_num(p[:, 0]), -50, 50), np.clip(np.nan_to_num(p[:, 1]), -50, 50)
    ill = np.full(len(px), L["ambient"])
    for lx, ly in lamps:
        r2 = (px - lx) ** 2 + (py - ly) ** 2 + L["height"] ** 2
        ill += L["lamp"] * (L["height"] ** 2 / r2) ** 1.5 * np.exp(-((px - lx) ** 2 + (py - ly) ** 2) / (2 * L["spread"] ** 2))
    out = bgr * ill[:, None] * np.array(L["tint"])[None, :]
    flo = np.nonzero(fl)[0]
    for lx, ly in lamps:                      # mirror image of the lamp on the shiny floor
        f = o[2] / (o[2] + L["height"])
        mx, my = o[0] + (lx - o[0]) * f, o[1] + (ly - o[1]) * f
        g = L["glare"] * np.exp(-((px[flo] - mx) ** 2 + (py[flo] - my) ** 2) / (2 * L["glare_r"] ** 2))
        out[flo] += g[:, None]
    gain = float(np.clip(L["target"] / max(1.0, out[len(out) // 2:].mean()), 1.0, L["max_gain"]))   # auto gain, metered on the lower half
    out = out * gain + self._nrng.normal(0, L["noise_per_gain"] * gain, out.shape)
    return out


World.light = _light


def quat(roll, pitch, yaw):
    cy, sy, cp, sp, cr, sr = (math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(roll / 2), math.sin(roll / 2))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def static_tfs(cam: Camera):
    """base_link -> oak -> oak_rgb_camera_optical_frame (+ oak_imu_frame), as camera.launch.py publishes."""
    from geometry_msgs.msg import TransformStamped
    out = []
    for parent, child, xyz, rpy in (("base_link", "oak", (cam.x, cam.y, cam.z), (0, cam.pitch, 0)),
                                    ("oak", "oak_rgb_camera_optical_frame", (0, 0, 0), (-math.pi / 2, 0, -math.pi / 2)),
                                    ("oak", "oak_imu_frame", (0, 0, 0), (0, 0, 0))):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        q = quat(*rpy)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        out.append(t)
    return out


def render_check():
    """quick sanity: python3 simworld.py -> writes /tmp/simworld.png"""
    import cv2
    w = World(track=Track())
    w.boxes.append(Box((1.0, -1.3, 0), (1.15, -1.1, 0.25), "obstacle", 5))
    x, y, yaw = w.track.pose(0.0)
    bgr, dep, cls, _ = w.render(x, y, yaw, Camera())
    cv2.imwrite("/tmp/simworld.png", np.hstack([bgr, cv2.applyColorMap(cv2.convertScaleAbs(dep, alpha=255 / 4000), cv2.COLORMAP_TURBO),
                                                 cv2.cvtColor(cls * 80, cv2.COLOR_GRAY2BGR)]))


if __name__ == "__main__":
    render_check()
