"""Reference picture of the local costmap (same rules as costmap_node.publish, the car's real size and live-view colors)."""
import cv2
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RES, HALF, LINE_W = 0.05, 1.13 / 2, 0.10
INSC, DECAY, OFF = 0.279 / 2 + 0.10, 0.25, 70          # car width / 2 + margin_m; cost_decay_m; offtrack_cost
RC = 1.30                                               # U-turn centerline radius (the manual lap's ~0.2 rad)
CAR = (-1.0, 0.0)                                       # rear axle, heading +x, just before the U-turn
x = np.arange(-5.0, 3.0, RES) + RES / 2
y = np.arange(-2.7, 5.3, RES) + RES / 2
X, Y = np.meshgrid(x, y)

d1 = np.where(X <= 0, np.abs(Y), np.hypot(X, Y))
d3 = np.where(X <= 0, np.abs(Y - 2 * RC), np.hypot(X, Y - 2 * RC))
d2 = np.where(X >= 0, np.abs(np.hypot(X, Y - RC) - RC), np.inf)
dc = np.minimum(np.minimum(d1, d3), d2)
line = np.abs(dc - HALF) <= LINE_W / 2
on_track = dc <= HALF
planter = (X >= 2.05) & (X <= 2.9) & (Y >= 0.3) & (Y <= 2.3)
cone = np.hypot(X - 0.80, Y - 0.82) <= 0.08

cx = CAR[0] + 0.292                                     # camera, 120 deg view, 3 m past the bumper
ang = np.degrees(np.arctan2(Y, X - cx))
view = (np.abs(ang) <= 60) & (np.hypot(X - cx, Y) <= 0.419 - 0.292 + 3.0)
seen = view | ((X <= CAR[0] + 0.3) & (np.abs(Y) <= 1.3))   # + the straight it came down


def costmap(found):
    lethal = (line & found & seen) | ((planter | cone) & seen)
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


def to_img(c):
    img = np.full(c.shape + (3,), 128, np.uint8)
    k = c >= 0
    img[k] = np.stack([255 - 2 * c[k]] * 3, 1).clip(0, 255).astype(np.uint8)
    img[c == 100] = (220, 30, 30)
    return img


good = costmap(np.ones_like(line))
bad = costmap(~(X > CAR[0] + 0.9))                      # night: none of the U-turn's paint found

fig = plt.figure(figsize=(17, 6.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.18)
ext = [x[0] - RES / 2, x[-1] + RES / 2, y[0] - RES / 2, y[-1] + RES / 2]


def car_draw(ax):
    L, W = 0.483, 0.279
    ax.add_patch(plt.Rectangle((CAR[0] - (L - 0.419), -W / 2), L, W, color="#1f4fd8", zorder=5))
    ax.annotate("", (CAR[0] + 0.8, 0), (CAR[0] + 0.3, 0), arrowprops=dict(arrowstyle="-|>", color="#1f4fd8", lw=2), zorder=6)


def label(ax, xy, txt, color="black"):
    ax.text(*xy, txt, fontsize=8.5, color=color, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5), zorder=7)


ax = fig.add_subplot(gs[0])
ax.imshow(to_img(good), origin="lower", extent=ext, interpolation="nearest")
car_draw(ax)
th = np.linspace(-np.pi / 2, np.pi / 2, 60)
px = np.r_[np.linspace(CAR[0] + 0.3, 0, 20), RC * np.cos(th), np.linspace(0, -2.0, 15)]
py = np.r_[np.zeros(20), RC + RC * np.sin(th), np.full(15, 2 * RC)]
ax.plot(px, py, color="#14a84a", lw=2.2, zorder=4)
ax.set_title("SHOULD look like: both lines are walls all the way round", fontsize=11, fontweight="bold")
label(ax, (-4.7, -1.2), "white lines = walls (red)")
label(ax, (-0.35, 0.95), "cone")
label(ax, (2.1, 2.55), "planter")
label(ax, (-4.7, 1.0), "off the track: 70")
label(ax, (-3.4, 4.3), "not seen yet: unknown")
label(ax, (-1.9, 2.85), "planner path")

ax = fig.add_subplot(gs[1])
ax.imshow(to_img(bad), origin="lower", extent=ext, interpolation="nearest")
car_draw(ax)
ax.set_title("What it was in the U-turn at night (paint not found)", fontsize=11, fontweight="bold")
label(ax, (-0.3, 1.25), "everything ahead looks free:\nno lines -> 'no track lines\nahead' -> reverses", "#b00000")
label(ax, (2.1, 2.55), "planter")
for a in fig.axes[:2]:
    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_aspect("equal"); a.set_xlabel("m"); a.grid(alpha=0.15)

ax = fig.add_subplot(gs[2])
yy = np.linspace(-1.0, 1.0, 801)
dl = np.minimum(np.abs(yy - HALF), np.abs(yy + HALF)) - LINE_W / 2       # to the nearest line's edge
cs = np.zeros_like(yy)
ramp = (dl > INSC) & (dl < INSC + DECAY)
cs[ramp] = 98 * (1 - (dl[ramp] - INSC) / DECAY)
outside = (np.abs(yy) > HALF) & (dl > INSC)
cs[outside] = np.maximum(cs[outside], OFF)
cs[dl <= INSC] = 99
cs[dl <= 0] = 100
ax.fill_between(yy, cs, color="#888", alpha=0.35)
ax.plot(yy, cs, color="#333", lw=1.8)
for s in (-1, 1):
    ax.axvspan(s * HALF - LINE_W / 2, s * HALF + LINE_W / 2, color="#dc1e1e", alpha=0.85)
ax.set_xlim(-1.0, 1.0); ax.set_ylim(0, 112)
ax.set_xlabel("across the track (m), 0 = middle"); ax.set_ylabel("cost (0 free ... 100 wall)")
ax.set_title("Cost across the straight (car 27.9 cm wide)", fontsize=11, fontweight="bold")
ax.annotate("only ~5 cm in the middle\nis fully free (cost 0)", (0, 1), (-0.45, 22), fontsize=8.5, ha="center",
            arrowprops=dict(arrowstyle="->", color="#14a84a"))
ax.text(0.565, 104, "line 100", ha="center", fontsize=8)
ax.text(0.38, 101.5, "99", ha="center", fontsize=8)
ax.text(0.22, 50, "ramp\n98->0", ha="center", fontsize=8)
ax.text(0.86, 76, "off\ntrack 70", ha="center", fontsize=8)
ax.grid(alpha=0.2)
fig.legend(handles=[Patch(color="#dc1e1e", label="100 wall: line / obstacle"),
                    Patch(color="#3c3c3c", label="99 car's center can't go here"),
                    Patch(color="#aaaaaa", label="1-98 getting close, 70 off the track"),
                    Patch(fc="white", ec="#999", label="0 free"),
                    Patch(color="#808080", label="unknown (not seen)"), Patch(color="#1f4fd8", label="car")],
           loc="lower center", ncol=6, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.03))
plt.savefig(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "costmap_topdown.png"), dpi=120, bbox_inches="tight")
