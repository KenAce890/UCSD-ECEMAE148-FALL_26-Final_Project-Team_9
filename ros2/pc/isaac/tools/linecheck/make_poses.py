"""usage: mkposes.py S0 S1 STEP TAG -> TAG_names.txt (dataset1 frames with s in [S0, S1], every STEP-th) + TAG_poses.json"""
import json, math, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
s0, s1, step, tag = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = json.load(open(f"{DATA}/frames_s.json")); T = {os.path.basename(f["file_path"]): f for f in json.load(open("/mnt/c/Users/cngam/dataset1_splat_model/transforms.json"))["frames"]}
sel = [r for r in rows if s0 <= r[1] <= s1][::step]; out = []
for r in sel:
    M = np.array(T[r[0]]["transform_matrix"]); fwd = -M[:3, 2]; yaw = math.atan2(fwd[1], fwd[0])
    out.append([r[0][:-4], float(M[0, 3] - 0.292 * math.cos(yaw)), float(M[1, 3] - 0.292 * math.sin(yaw)), yaw])
open(f"{DATA}/{tag}_names.txt", "w").write("\n".join(o[0] for o in out) + "\n"); json.dump(out, open(f"{DATA}/{tag}_poses.json", "w"))
print(tag, len(out), "frames, s", s0, "-", s1)
