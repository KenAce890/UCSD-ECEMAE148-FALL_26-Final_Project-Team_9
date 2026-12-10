"""
pc/splat_pack.py round trip, no ROS: a VIGS-like .ply (Gaussians on a floor with tape lines, a few walls, random
rotations), packed to .splat.gz and back. Checks: positions exact, colors / opacity within 8-bit steps, rotations
within ~1°, scales exact, file much smaller, Gaussian count kept.
    python3 tests/splat_pack_check.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pc"))
import splat_pack as sp  # noqa: E402

rng = np.random.default_rng(1)
N = 300_000
v = np.zeros(N, np.dtype([(k, "<f4") for k in sp.PLY_FIELDS]))
# floor 8 x 5 m with two tape lines, plus a few vertical walls (as a track splat looks)
x, y = rng.uniform(-4, 4, N), rng.uniform(-2.5, 2.5, N)
z = np.where(rng.random(N) < 0.85, rng.normal(-0.18, 0.004, N), rng.uniform(-0.18, 1.0, N))
v["x"], v["y"], v["z"] = x, y, z
line = (np.abs(np.abs(y) - 0.6) < 0.025) & (z < -0.15)
gray = np.where(line, 0.92, rng.uniform(0.25, 0.45, N))
rgb = np.c_[gray, gray, gray] + rng.normal(0, 0.02, (N, 3))
v["f_dc_0"], v["f_dc_1"], v["f_dc_2"] = ((rgb - 0.5) / sp.SH_C0).T
v["scale_0"], v["scale_1"], v["scale_2"] = np.log(rng.uniform(0.002, 0.03, (N, 3))).T
q = rng.normal(size=(N, 4))
q /= np.linalg.norm(q, axis=1, keepdims=True)
v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"] = q.T
al = rng.uniform(0.06, 0.99, N)
v["opacity"] = np.log(al / (1 - al))

results = []


def check(name, ok, detail):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


with tempfile.TemporaryDirectory() as d:
    ply = os.path.join(d, "lap_1.ply")
    sp.write_ply(ply, v)
    tool = os.path.join(HERE, "..", "pc", "splat_pack.py")
    print(subprocess.run([sys.executable, tool, ply], capture_output=True, text=True).stdout.strip())
    gz = os.path.join(d, "lap_1.splat.gz")
    subprocess.run([sys.executable, tool, gz, "--unpack"], check=True, capture_output=True)
    back = sp.read_ply(os.path.join(d, "lap_1.unpacked.ply"))
    ratio = os.path.getsize(ply) / os.path.getsize(gz)
    check("same number of Gaussians", len(back) == N, f"{len(back):,} of {N:,}")
    # back is in Morton order: match by exact positions
    key = lambda a: np.lexsort((a["z"], a["y"], a["x"]))  # noqa: E731
    a, b = v[key(v)], back[key(back)]
    pos_err = max(float(np.abs(a[k] - b[k]).max()) for k in ("x", "y", "z"))
    check("positions exact", pos_err == 0.0, f"max error {pos_err} m")
    s_err = max(float(np.abs(np.exp(a[k]) / np.exp(b[k]) - 1).max()) for k in ("scale_0", "scale_1", "scale_2"))
    check("scales exact (float32)", s_err < 1e-5, f"max relative error {s_err:.1e}")
    c_err = max(float(np.abs(sp.SH_C0 * (a[k] - b[k])).max()) for k in ("f_dc_0", "f_dc_1", "f_dc_2"))
    check("colors within an 8-bit step", c_err <= 0.6 / 255, f"max error {c_err * 255:.2f} / 255")
    sig = lambda t: 1 / (1 + np.exp(-t.astype(np.float64)))  # noqa: E731
    o_err = float(np.abs(sig(a["opacity"]) - sig(b["opacity"])).max())
    check("opacity within an 8-bit step", o_err <= 0.6 / 255, f"max error {o_err * 255:.2f} / 255")
    qa = np.stack([a[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    qb = np.stack([b[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
    ang = np.degrees(2 * np.arccos(np.clip(np.abs((qa * qb).sum(1)), 0, 1)))
    check("rotations within ~1°", np.percentile(ang, 99) < 1.0 and ang.max() < 2.0,
          f"99% within {np.percentile(ang, 99):.2f}°, max {ang.max():.2f}°")
    check("much smaller to copy", ratio > 1.8, f"{os.path.getsize(ply) / 1e6:.1f} MB -> {os.path.getsize(gz) / 1e6:.1f} MB"
          f" ({ratio:.1f}x; random test data compresses worse than a real splat)")
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
