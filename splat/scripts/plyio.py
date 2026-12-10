"""Minimal binary-little-endian PLY reader/writer for Gaussian splat files."""
import numpy as np

_T = {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1", "int": "<i4", "double": "<f8"}

def read_ply(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        fmt, n, props = None, 0, []
        while True:
            line = f.readline().decode().strip()
            if line.startswith("format"): fmt = line.split()[1]
            elif line.startswith("element vertex"): n = int(line.split()[2])
            elif line.startswith("property"): _, t, name = line.split(); props.append((name, _T[t]))
            elif line == "end_header": break
        assert fmt == "binary_little_endian", fmt
        return np.frombuffer(f.read(), dtype=np.dtype(props), count=n).copy()

def write_ply(path, v):
    inv = {"<f4": "float", "|u1": "uchar", "<i4": "int", "<f8": "double"}
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(v)}\n".encode())
        for name in v.dtype.names: f.write(f"property {inv[v.dtype[name].str]} {name}\n".encode())
        f.write(b"end_header\n"); f.write(v.tobytes())
