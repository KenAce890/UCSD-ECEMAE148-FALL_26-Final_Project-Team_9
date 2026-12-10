"""Turn the splat's capture trajectory (nerfstudio transforms.json, metric, +z up) into
files for an sdsandbox (DonkeyCar sim) Unity scene.

Writes, into OUT_DIR (copy it to <sdsim>/Assets/Resources/Track/):
  <name>_path.txt   centerline for PathManager "doLoadPointPath" (x,y,z per line, Unity coords)
  <name>_poses.txt  every capture camera pose in Unity coords (for the SplatPoseCheck component)
  <name>_info.json  start pose, ground bounds, camera height/pitch/FOV (read by SplatTrackBuilder)

Coordinate mapping (world is right-handed +z up, Unity is left-handed +y up):
  unity = scale * (world.x, world.z, world.y)      scale = 8 by default (sdsandbox: 8 units = 1 m)

Pure Python, no numpy.  usage:
  python make_unity_track_files.py TRANSFORMS_JSON OUT_DIR [--name track2] [--spacing 0.25]
"""
import argparse, json, math, os

ap = argparse.ArgumentParser()
ap.add_argument("transforms")
ap.add_argument("out_dir")
ap.add_argument("--name", default="track2")
ap.add_argument("--spacing", type=float, default=0.25, help="centerline point spacing, m")
ap.add_argument("--close_tol", type=float, default=0.5, help="lap closes when back within this many m")
ap.add_argument("--max_jump", type=float, default=1.0, help="frame-to-frame gap that breaks a lap, m")
ap.add_argument("--scale", type=float, default=8.0,
                help="Unity units per meter. sdsandbox uses 8 (its car is built 8x, telemetry pos is divided by 8)")
a = ap.parse_args()

T = json.load(open(a.transforms))
fr = T["frames"]
M = [f["transform_matrix"] for f in fr]
P = [(m[0][3], m[1][3], m[2][3]) for m in M]                  # camera centers (world)
FWD = [(-m[0][2], -m[1][2], -m[2][2]) for m in M]             # OpenGL camera looks down -z
UP = [(m[0][1], m[1][1], m[2][1]) for m in M]
n = len(P)
xy = [(p[0], p[1]) for p in P]
cum = [0.0]
for i in range(1, n):
    cum.append(cum[-1] + math.dist(xy[i], xy[i - 1]))
jump = [False] + [math.dist(xy[i], xy[i - 1]) > a.max_jump for i in range(1, n)]

def heading(i):
    f = FWD[i]; h = math.hypot(f[0], f[1]); return (f[0] / h, f[1] / h)

# ---------- 1. find clean laps (start..return to start, no gaps) ----------
laps = []
i = 0
while i < n:
    found = None
    for j in range(i + 1, n):
        if jump[j]: break
        L = cum[j] - cum[i]
        if L > 80: break
        if L > 25 and math.dist(xy[j], xy[i]) < a.close_tol:
            hi, hj = heading(i), heading(j)
            if hi[0] * hj[0] + hi[1] * hj[1] > 0.8:
                found = j; break
    if found: laps.append((i, found)); i = found
    else: i += 5
if not laps:
    raise SystemExit("no closed lap found; try a larger --close_tol")
lens = sorted(cum[j] - cum[i] for i, j in laps)
med = lens[len(lens) // 2]
ref = min(laps, key=lambda l: abs((cum[l[1]] - cum[l[0]]) - med))
print(f"{len(laps)} clean laps, lengths {[round(x, 1) for x in lens]} m; reference lap frames {ref}")

# ---------- 2. resample the reference lap at even spacing (closed) ----------
seg = list(range(ref[0], ref[1]))
pts = [xy[k] for k in seg]
pts.append(pts[0])
res = [pts[0]]
carry = 0.0
for k in range(1, len(pts)):
    p0, p1 = pts[k - 1], pts[k]
    d = math.dist(p0, p1); t = a.spacing - carry
    while t <= d:
        u = t / d; res.append((p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1]))); t += a.spacing
    carry = d - (t - a.spacing)
if math.dist(res[-1], res[0]) < a.spacing * 0.5: res.pop()
N = len(res)

# ---------- 3. average all laps onto it (same place, same direction) ----------
def tangent(k):
    p, q = res[(k - 1) % N], res[(k + 1) % N]; d = math.dist(p, q) or 1; return ((q[0] - p[0]) / d, (q[1] - p[1]) / d)
grid = {}
for k in range(n):
    grid.setdefault((int(math.floor(xy[k][0])), int(math.floor(xy[k][1]))), []).append(k)
avg = []
for k in range(N):
    c, tg = res[k], tangent(k)
    sx = sy = w = 0.0
    gx, gy = int(math.floor(c[0])), int(math.floor(c[1]))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for f in grid.get((gx + dx, gy + dy), []):
                if math.dist(xy[f], c) > 0.6: continue
                h = heading(f)
                if h[0] * tg[0] + h[1] * tg[1] < 0.7: continue
                # only the across-track offset counts, so points don't bunch along the path
                off = (xy[f][0] - c[0]) * -tg[1] + (xy[f][1] - c[1]) * tg[0]
                sx += c[0] + off * -tg[1]; sy += c[1] + off * tg[0]; w += 1
    avg.append((sx / w, sy / w) if w else c)
# circular smoothing
W = 3
sm = []
for k in range(N):
    xs = [avg[(k + d) % N] for d in range(-W, W + 1)]
    sm.append((sum(p[0] for p in xs) / len(xs), sum(p[1] for p in xs) / len(xs)))
moved = max(math.dist(s, r) for s, r in zip(sm, res))
print(f"centerline: {N} points, {N * a.spacing:.1f} m; averaging moved points up to {moved:.2f} m")

# ---------- 4. write files ----------
os.makedirs(a.out_dir, exist_ok=True)
K = a.scale
U = lambda v: (v[0], v[2], v[1])           # world -> Unity axes (directions)
UP_ = lambda v: (K * v[0], K * v[2], K * v[1])  # world -> Unity positions (scaled)
PATH_Y = 0.1                       # PathManager subtracts 0.1, so nodes land on the floor (y = 0)
with open(os.path.join(a.out_dir, f"{a.name}_path.txt"), "w", newline="\n") as f:
    for p in sm:
        f.write(f"{K * p[0]:.4f},{PATH_Y:.4f},{K * p[1]:.4f}\n")
with open(os.path.join(a.out_dir, f"{a.name}_poses.txt"), "w", newline="\n") as f:
    for k in range(n):
        vals = UP_(P[k]) + U(FWD[k]) + U(UP[k])
        f.write(f"{k}," + ",".join(f"{v:.5f}" for v in vals) + "\n")

s0, s1 = sm[0], sm[1]
yaw = math.degrees(math.atan2(s1[0] - s0[0], s1[1] - s0[1]))  # Unity yaw: atan2(dx, dz); world y -> Unity z
zs = sorted(p[2] for p in P)
pitch = sorted(math.degrees(math.asin(max(-1, min(1, f[2])))) for f in FWD)
vfov = 2 * math.degrees(math.atan(T["h"] / 2 / T["fl_y"]))
hfov = 2 * math.degrees(math.atan(T["w"] / 2 / T["fl_x"]))
allx, ally = [p[0] for p in P], [p[1] for p in P]
info = {
    "name": a.name,
    "pathName": f"{a.name}_path",
    "worldScale": K,
    "startPos": [K * s0[0], 0.0, K * s0[1]],
    "startYawDeg": yaw,
    "groundCenter": [K * (min(allx) + max(allx)) / 2, 0.0, K * (min(ally) + max(ally)) / 2],
    "groundSize": [K * (max(allx) - min(allx) + 60.0), 1.0, K * (max(ally) - min(ally) + 60.0)],
    "camHeightM": zs[len(zs) // 2],
    "camHeightUnity": K * zs[len(zs) // 2],
    "camPitchDownDeg": -pitch[len(pitch) // 2],
    "captureVFovDeg": vfov,
    "captureHFovDeg": hfov,
    "lapLengthM": N * a.spacing,
    "lapLengthUnity": K * N * a.spacing,
}
json.dump(info, open(os.path.join(a.out_dir, f"{a.name}_info.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
print(f"wrote {a.name}_path.txt, {a.name}_poses.txt, {a.name}_info.json to {a.out_dir}")
