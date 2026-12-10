"""The reference costmap seen from the car's camera (0.237 m up, 0.044 rad down), next to the camera's view itself."""
import cv2
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RES, HALF, LINE_W = 0.02, 1.13 / 2, 0.10
INSC, DECAY, OFF = 0.279 / 2 + 0.10, 0.25, 70
RC = 1.30
CAR_X = -1.0
CAM = np.array([CAR_X + 0.292, 0.0, 0.237])
PITCH = 0.044
RANGE = 0.419 - 0.292 + 3.0                        # costmap: floor up to 3 m past the bumper

x = np.arange(-3.0, 6.0, RES) + RES / 2
y = np.arange(-4.0, 6.0, RES) + RES / 2
X, Y = np.meshgrid(x, y)


def dist_center(X, Y):
    d1 = np.where(X <= 0, np.abs(Y), np.hypot(X, Y))
    d3 = np.where(X <= 0, np.abs(Y - 2 * RC), np.hypot(X, Y - 2 * RC))
    d2 = np.where(X >= 0, np.abs(np.hypot(X, Y - RC) - RC), np.inf)
    return np.minimum(np.minimum(d1, d3), d2)


def along(X, Y):                                     # distance along the centerline (for the yellow dashes)
    return np.where(X <= 0, np.where(Y < RC, X, -X + np.pi * RC), np.arctan2(Y - RC, X) * RC + np.pi * RC / 2)


dc = dist_center(X, Y)
line = np.abs(dc - HALF) <= LINE_W / 2
on_track = dc <= HALF
BOXES = [((2.05, 0.3, 0.0), (2.9, 2.3, 0.55), (150, 170, 185)),          # planter (bgr-ish rgb below)
         ((0.72, 0.74, 0.0), (0.88, 0.90, 0.30), (240, 110, 30))]          # cone
foot = np.zeros_like(line)
for (x0, y0, _), (x1, y1, _), _ in BOXES:
    foot |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
seen = np.hypot(X - CAM[0], Y - CAM[1]) <= RANGE


def costmap(found):
    lethal = (line & found & seen) | (foot & seen)
    dist = cv2.distanceTransform((~lethal).astype(np.uint8), cv2.DIST_L2, 5) * RES
    c = np.zeros(X.shape, np.int16)
    ramp = (dist > INSC) & (dist < INSC + DECAY)
    c[ramp] = np.round(98 * (1 - (dist[ramp] - INSC) / DECAY))
    off = (~on_track) & seen & found & ~lethal
    c[off] = np.maximum(c[off], OFF)
    c[dist <= INSC] = 99
    c[lethal] = 100
    c[~(seen | lethal)] = -1
    return c


def cost_rgb(c):
    img = np.full(c.shape + (3,), 128, np.uint8)
    k = c >= 0
    img[k] = np.stack([255 - 2 * c[k]] * 3, 1).clip(0, 255).astype(np.uint8)
    img[c == 100] = (220, 30, 30)
    return img


def scene_rgb():
    img = np.zeros(X.shape + (3,), np.uint8)
    img[:] = (176, 168, 152)                                        # concrete off the track
    img[on_track] = (96, 96, 100)                                   # track asphalt
    dash = (dc <= 0.05) & (np.sin(2 * np.pi * along(X, Y) / 0.6) > 0)
    img[dash] = (225, 190, 40)
    img[line] = (240, 240, 240)
    return img


# camera rays (pinhole, 110 deg wide for the picture; the real lens is wider with distortion)
W, H = 640, 400
f = (W / 2) / np.tan(np.radians(55))
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
fwd, left, up = np.ones_like(u), -(u - W / 2) / f, -(v - H / 2) / f
fwd, up = fwd * np.cos(PITCH) + up * np.sin(PITCH), up * np.cos(PITCH) - fwd * np.sin(PITCH)   # tilted down
D = np.stack([fwd, left, up], -1)
D /= np.linalg.norm(D, axis=-1, keepdims=True)

t_floor = np.where(D[..., 2] < -1e-6, -CAM[2] / np.minimum(D[..., 2], -1e-6), np.inf)
t_hit, box_col = t_floor.copy(), np.full((H, W), -1)
for k, ((x0, y0, z0), (x1, y1, z1), _) in enumerate(BOXES):        # ray / box (slab test)
    lo = (np.array([x0, y0, z0]) - CAM) / np.where(D == 0, 1e-9, D)
    hi = (np.array([x1, y1, z1]) - CAM) / np.where(D == 0, 1e-9, D)
    tn, tf = np.minimum(lo, hi).max(-1), np.maximum(lo, hi).min(-1)
    hit = (tn <= tf) & (tn > 0) & (tn < t_hit)
    t_hit[hit], box_col[hit] = tn[hit], k
P = CAM + D * np.where(np.isfinite(t_floor), t_floor, 0)[..., None]
gi = np.clip(((P[..., 0] - x[0]) / RES).astype(int), 0, len(x) - 1)
gj = np.clip(((P[..., 1] - y[0]) / RES).astype(int), 0, len(y) - 1)
floor_vis = np.isfinite(t_floor) & (box_col < 0)
inside = (P[..., 0] >= x[0]) & (P[..., 0] <= x[-1]) & (P[..., 1] >= y[0]) & (P[..., 1] <= y[-1])


def render(floor_img, sky, box_alpha):
    out = np.zeros((H, W, 3), np.uint8)
    out[:] = sky
    m = floor_vis & inside
    out[m] = floor_img[gj[m], gi[m]]
    out[floor_vis & ~inside] = sky
    for k, (_, _, col) in enumerate(BOXES):
        b = box_col == k
        shade = np.clip(0.75 + 0.25 * np.abs(D[..., 1]), 0, 1)[b][:, None]
        base = (np.array(col)[None] * shade)
        out[b] = (box_alpha * base + (1 - box_alpha) * out[b]).astype(np.uint8) if box_alpha < 1 else base.astype(np.uint8)
    return out


cam_view = render(scene_rgb(), (60, 70, 92), 1.0)
good = render(cost_rgb(costmap(np.ones_like(line))), (128, 128, 128), 0.55)
bad = render(cost_rgb(costmap(~(X > CAR_X + 0.9))), (128, 128, 128), 0.55)

# planner path on the good view
th = np.linspace(-np.pi / 2, np.pi / 2, 80)
pts = np.c_[np.r_[np.linspace(CAR_X + 0.45, 0, 20), RC * np.cos(th)], np.r_[np.zeros(20), RC + RC * np.sin(th)]]
uv = []
for px, py in pts:
    d = np.array([px, py, 0.0]) - CAM
    fw = d[0] * np.cos(PITCH) - d[2] * np.sin(PITCH)
    upc = d[2] * np.cos(PITCH) + d[0] * np.sin(PITCH)
    if fw > 0.05:
        uv.append((W / 2 - f * d[1] / fw, H / 2 - f * upc / fw))
uv = np.array(uv)
uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] <= W) & (uv[:, 1] >= 0) & (uv[:, 1] <= H)]   # only what's in the image

fig, axs = plt.subplots(1, 3, figsize=(19, 4.9))
for a, img, t in zip(axs, (cam_view, good, bad), (
        "1. What the camera sees (just before the U-turn)",
        "2. Costmap SHOULD look like this from the car",
        "3. What it was at night: turn paint not found")):
    a.imshow(img); a.set_title(t, fontsize=11, fontweight="bold"); a.set_xticks([]); a.set_yticks([])
axs[1].plot(uv[:, 0], uv[:, 1], color="#14a84a", lw=2.5)
for a in axs:
    a.set_xlim(0, W); a.set_ylim(H, 0)
bb = dict(fc="white", ec="none", alpha=0.85, pad=1.5)
axs[0].text(10, 385, "white edge lines, yellow dashed center, cone, planter", fontsize=8.5, bbox=bb)
axs[1].text(8, 385, "lines = red walls; dark band = car's center can't go; white = free", fontsize=8.5, bbox=bb)
axs[1].text(400, 330, "planner path", fontsize=8.5, color="#0d6e30", bbox=bb)
axs[1].text(8, 60, "beyond 3 m: unknown (gray)", fontsize=8.5, bbox=bb)
axs[2].text(150, 120, "turn looks like open white floor:\n'no track lines ahead' -> reverses", fontsize=8.5, color="#b00000", bbox=bb)
fig.legend(handles=[Patch(color="#dc1e1e", label="100 wall: line / obstacle"),
                    Patch(color="#3c3c3c", label="99 car's center can't go"),
                    Patch(color="#aaaaaa", label="1-98 close to a wall, 70 off the track"),
                    Patch(fc="white", ec="#999", label="0 free"),
                    Patch(color="#808080", label="unknown (not seen / > 3 m)")],
           loc="lower center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.02))
plt.savefig(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "costmap_pov.png"), dpi=110, bbox_inches="tight")
