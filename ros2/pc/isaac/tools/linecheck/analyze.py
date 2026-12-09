"""Yellow dashes + white lines in the U-turn, with the costmap's own line finder (linefind.floor_lines).
usage: analyze.py real            (dataset1 night frames, depth used for the floor plane and floor test)
       analyze.py sim RUN FRAMES  (sim frames from robocar_isaac.py --save-frames; s from /sim/ground_truth)"""
import glob, json, math, os, sys
import cv2, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
DATA = os.environ.get("LINECHECK_DATA", os.path.expanduser("~/sim_runs/linecheck"))   # frames, depth, results (README)
from lfcore import *
from lfcore import _wrap
mode = sys.argv[1]
items = []
if mode in ("real", "replay"):
    rows = {r[0][:-4]: r for r in json.load(open(f"{DATA}/frames_s.json"))}
    src = f"{DATA}/img" if mode == "real" else "/mnt/c/Users/cngam/isaac_assets/replay_uturn"
    for f in sorted(glob.glob(f"{src}/*.jpg")):
        b = os.path.basename(f)[:-4]
        items.append((rows[b][1], f, f"{DATA}/dep/{b}.png" if mode == "real" else f"{src}/{b}.png"))
else:
    import rosbag2_py, bisect
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    run_dir, frames = sys.argv[2], sys.argv[3]
    A = json.load(open(os.path.join(H, '..', '..', 'courtyard_align.json')))["courtyard_to_world"]; z = np.load(os.path.join(H, '..', '..', '..', '..', 'tests', 'courtyard.npz'))
    C = (np.array(A["R"]) @ z["center"][:, :2].T).T + np.array(A["t"])
    seg = np.diff(np.vstack([C, C[:1]]), axis=0); S = np.r_[0, np.cumsum(np.hypot(*seg.T))]; ds = np.hypot(*seg.T)
    rd = rosbag2_py.SequentialReader(); rd.open(rosbag2_py.StorageOptions(uri=f"{run_dir}/bag", storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    ty = {t.name: t.type for t in rd.get_all_topics_and_types()}; gt = ([], [])
    while rd.has_next():
        t, d, ts = rd.read_next()
        if t == "/sim/ground_truth":
            m = deserialize_message(d, get_message(ty[t])); gt[0].append(ts * 1e-9); gt[1].append((m.pose.pose.position.x, m.pose.pose.position.y))
    for f in sorted(glob.glob(f"{frames}/cam_*_*.jpg"))[::3]:
        st = float(os.path.basename(f)[:-4].split("_")[2]); i = max(0, bisect.bisect_right(gt[0], st) - 1)
        x, y_ = gt[1][i]; d = np.array([x, y_]) - C
        t_ = np.clip(np.einsum("ij,ij->i", d, seg) / np.einsum("ij,ij->i", seg, seg), 0, 1)
        q = C + seg * t_[:, None]; j = int(np.argmin(np.hypot(*(np.array([x, y_]) - q).T)))
        items.append((float(S[j] + t_[j] * ds[j]), f, None))

res = []; sheet = []
for s, f, dp in items:
    bgr = cv2.imread(f); dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED) if dp else None
    o, small = run(bgr, dep); o["s"] = s; o["file"] = os.path.basename(f); res.append(o)
    if 32.6 <= s <= 35.0 and len(sheet) < 400: sheet.append((s, overlay(small, o, f"{mode} s {s:.1f} dashes {o['dashes']} lines {o['line_strokes']}")))
    if mode in ("real", "replay"): cv2.imwrite(f"{DATA}/ov_{mode}_{os.path.basename(f)}", overlay(small, o, f"{mode} s {s:.1f} dashes {o['dashes']} lines {o['line_strokes']}"))

def zone(s):
    return "approach 31.0-33.9" if 31.0 <= s < 33.9 else "U-turn 33.9-34.5" if 33.9 <= s <= 34.5 else \
        "exit 34.5-35.5" if 34.5 < s <= 35.5 else "rest of track"
print(f"[{mode}] {len(res)} frames")
print(f"{'zone':20s} {'frames':>6s} {'floor V':>7s} {'yellow V p10/50/90':>20s} {'pass V>=60':>10s} {'0 dash':>7s} {'1':>5s} {'>=2':>5s} {'no line':>8s} {'line px before/after pairing':>28s}")
for zn in ["approach 31.0-33.9", "U-turn 33.9-34.5", "exit 34.5-35.5", "rest of track"]:
    rr = [o for o in res if zone(o["s"]) == zn]
    if not rr: continue
    dn = np.array([o["dashes"] for o in rr]); fv = [o["floor_v"] for o in rr if o.get("floor_v") is not None]
    yv = np.array([o["yel_cand_v"] for o in rr if o.get("yel_cand_v")]); pv = [o["yel_pass_v"] for o in rr if o.get("yel_pass_v") is not None]
    print(f"{zn:20s} {len(rr):6d} {np.median(fv) if fv else float('nan'):7.0f} "
          f"{('%.0f/%.0f/%.0f' % tuple(np.median(yv, 0))) if len(yv) else '-':>20s} {np.mean(pv) if pv else float('nan'):10.2f} "
          f"{np.mean(dn == 0):7.0%} {np.mean(dn == 1):5.0%} {np.mean(dn >= 2):5.0%} {np.mean([o['line_strokes'] == 0 for o in rr]):8.0%} {np.median([o['before_px'] for o in rr]):14.0f}/{np.median([o['lines_px'] for o in rr]):<13.0f}")
json.dump([{k: v for k, v in o.items() if not k.startswith("_")} for o in res], open(f"{DATA}/res_{mode}{os.environ.get('TAG', '')}.json", "w"))
if sheet:
    sheet.sort(key=lambda a: a[0]); pick = [sheet[i][1] for i in np.linspace(0, len(sheet) - 1, min(12, len(sheet))).astype(int)]
    while len(pick) % 4: pick.append(np.zeros_like(pick[0]))
    img = np.vstack([np.hstack(pick[i:i + 4]) for i in range(0, len(pick), 4)])
    cv2.imwrite(f"/mnt/c/Users/cngam/isaac_assets/check/uturn_dashes_{mode}{os.environ.get('TAG', '')}.jpg", img)
