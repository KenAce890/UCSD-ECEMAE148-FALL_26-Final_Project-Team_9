#!/usr/bin/env python3
"""
Pack a splat .ply (VIGS-Fusion / 3DGS layout) into a small .splat file for copying over WiFi and viewing.
    python3 splat_pack.py lap_3.ply                 -> lap_3.splat.gz  (gzip; ~2x smaller than the .ply in tests, depends on the scene)
    python3 splat_pack.py lap_3.ply --no-gzip       -> lap_3.splat     (opens in .splat web viewers as is)
    python3 splat_pack.py lap_3.splat.gz --unpack   -> lap_3.unpacked.ply (to check / to train from)

.splat (the common web-viewer format): 32 bytes per Gaussian, little endian:
    position xyz float32 (kept exact: positions are what make tape lines straight)
    scale xyz float32 (linear, not log)
    color RGBA uint8 (RGB from the f_dc_ terms, A = opacity)
    rotation uint8 x4 (w, x, y, z), q * 128 + 128
VIGS stores plain RGB (no view-dependent color), so nothing is lost there; colors / opacity / rotation are
8-bit (camera color is 8-bit anyway). Gaussians are sorted along a Morton (Z-order) curve so neighbours sit
together: gzip then compresses the positions well. Only numpy needed.
"""
import argparse
import gzip
import os
import sys

import numpy as np

SH_C0 = 0.28209479177387814
SPLAT = np.dtype([("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
PLY_FIELDS = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
              "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]


def read_ply(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            c = f.read(1)
            if not c:
                sys.exit(f"{path}: no PLY header")
            head += c
        lines = head.decode(errors="replace").splitlines()
        if not any("binary_little_endian" in x for x in lines):
            sys.exit(f"{path}: only binary little-endian PLY")
        n = next(int(x.split()[-1]) for x in lines if x.startswith("element vertex"))
        types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
        dt = np.dtype([(x.split()[2], types[x.split()[1]]) for x in lines if x.startswith("property")])
        v = np.frombuffer(f.read(n * dt.itemsize), dt, n)
    missing = [k for k in PLY_FIELDS if k not in v.dtype.names]
    if missing:
        sys.exit(f"{path}: missing {missing}")
    return v


def morton_order(p):
    """indices sorting points along a 3D Z-order curve (10 bits per axis)."""
    lo, hi = p.min(0), p.max(0)
    q = ((p - lo) / np.maximum(hi - lo, 1e-9) * 1023).astype(np.uint64)

    def spread(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249

    return np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << 1) | (spread(q[:, 2]) << 2), kind="stable")


def pack(v):
    pos = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    ok = np.isfinite(pos).all(1)
    v, pos = v[ok], pos[ok]
    out = np.zeros(len(v), SPLAT)
    out["pos"] = pos
    out["scale"] = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1))
    rgb = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    alpha = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    out["rgba"] = np.clip(np.c_[rgb, alpha] * 255 + 0.5, 0, 255).astype(np.uint8)
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)                      # same rotation, w >= 0
    out["rot"] = np.clip(q * 128 + 128.5, 0, 255).astype(np.uint8)
    return out[morton_order(pos)]


def unpack(a):
    v = np.zeros(len(a), np.dtype([(k, "<f4") for k in PLY_FIELDS]))
    v["x"], v["y"], v["z"] = a["pos"].T
    s = np.log(np.maximum(a["scale"], 1e-12))
    v["scale_0"], v["scale_1"], v["scale_2"] = s.T
    q = (a["rot"].astype(np.float64) - 128) / 128
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"] = q.T
    c = a["rgba"].astype(np.float64) / 255
    v["f_dc_0"], v["f_dc_1"], v["f_dc_2"] = ((c[:, :3] - 0.5) / SH_C0).T
    al = np.clip(c[:, 3], 1e-4, 1 - 1e-4)
    v["opacity"] = np.log(al / (1 - al))
    return v


def write_ply(path, v):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v)
                 + "".join(f"property float {k}\n" for k in PLY_FIELDS) + "end_header\n").encode())
        f.write(v.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--no-gzip", action="store_true")
    ap.add_argument("--unpack", action="store_true", help=".splat(.gz) -> .ply")
    a = ap.parse_args()
    if a.unpack:
        raw = gzip.open(a.input).read() if a.input.endswith(".gz") else open(a.input, "rb").read()
        out = a.output or a.input.replace(".splat.gz", "").replace(".splat", "") + ".unpacked.ply"
        write_ply(out, unpack(np.frombuffer(raw, SPLAT)))
        print(f"{out}: {len(raw) // SPLAT.itemsize:,} Gaussians")
        return
    v = read_ply(a.input)
    packed = pack(v).tobytes()
    base = os.path.splitext(a.input)[0]
    out = a.output or base + (".splat" if a.no_gzip else ".splat.gz")
    if a.no_gzip:
        open(out, "wb").write(packed)
    else:
        with gzip.open(out, "wb", compresslevel=6) as f:
            f.write(packed)
    n0, n1 = os.path.getsize(a.input), os.path.getsize(out)
    print(f"{out}: {len(packed) // SPLAT.itemsize:,} Gaussians, {n0 / 1e6:.1f} MB -> {n1 / 1e6:.1f} MB ({n0 / max(n1, 1):.1f}x smaller)")


if __name__ == "__main__":
    main()
