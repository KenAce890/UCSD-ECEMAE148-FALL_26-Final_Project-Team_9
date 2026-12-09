"""Convert nerfstudio-exported splat.ply (dataparser frame) to the metric world frame.
usage: to_metric.py RUN_DIR IN_PLY OUT_PLY"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply, write_ply

run, src, dst = sys.argv[1:4]
dp = json.load(open(f"{run}/dataparser_transforms.json"))
Tm, s = np.array(dp["transform"]), float(dp["scale"])
# With orientation/center = none, the only transform applied to poses & points is the scale. If the data dir
# holds colmap/sparse/0, nerfstudio still records its legacy COLMAP axis swap here as metadata only.
legacy = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0]], float)
assert np.allclose(Tm, np.eye(4)[:3]) or np.allclose(Tm, legacy), Tm
v = read_ply(src)
for c in ("x", "y", "z"): v[c] = v[c] / s
for c in ("scale_0", "scale_1", "scale_2"): v[c] = v[c] - np.log(s)   # log-scales
write_ply(dst, v)
print(f"dataparser scale {s:.5f} -> metric; {len(v)} gaussians; "
      f"xyz range x[{np.percentile(v['x'],1):.2f},{np.percentile(v['x'],99):.2f}] y[{np.percentile(v['y'],1):.2f},{np.percentile(v['y'],99):.2f}] "
      f"z[{np.percentile(v['z'],1):.2f},{np.percentile(v['z'],99):.2f}] m (1-99 pct)")
