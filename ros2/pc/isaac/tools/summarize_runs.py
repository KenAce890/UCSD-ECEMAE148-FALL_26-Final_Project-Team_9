#!/usr/bin/env python3
"""One table row per sim run: laps, reversals (per lap, per min, in the planter U-turn), full lock, min radius,
off-track events, obstacle stops, and the planner events behind them.
usage (sim_env sourced): summarize_runs.py RUN_DIR [...]   (~/sim_runs/LABEL with laps.json, metrics/, bag/)"""
import json, math, os, sys
import numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HERE = os.path.dirname(os.path.abspath(__file__))
L = np.load(os.path.join(HERE, "..", "track_dataset1_lines.npz"))
C = L["center"]; HWS = L["half_width"]; seg = np.diff(np.vstack([C, C[:1]]), axis=0); S = np.r_[0, np.cumsum(np.hypot(*seg.T))]
UTURN = (31.5, 36.5)          # planter U-turn on this centerline (tightest point ~34)


OUTLINE = [(dx, dy) for dx in (-0.064, 0.419) for dy in (-0.14, 0.14)]   # robocar26 corners, base_link


def proj(x, y):
    """(s, signed lateral offset, segment index) on the dash centerline"""
    p = np.array([x, y]); d = p - C
    t = np.clip(np.einsum("ij,ij->i", d, seg) / np.einsum("ij,ij->i", seg, seg), 0, 1)
    q = C + seg * t[:, None]; k = int(np.argmin(np.hypot(*(p - q).T)))
    n = np.array([-seg[k, 1], seg[k, 0]]) / np.hypot(*seg[k])
    return S[k] + t[k] * np.hypot(*seg[k]), float((p - q[k]) @ n), k


def s_of(x, y):
    return proj(x, y)[0]


def events(run):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=os.path.join(run, "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    ty = {t.name: t.type for t in r.get_all_topics_and_types()}
    pos, last_why, rev_prev, n_gt, off_on = None, "", False, 0, False
    ev = {"lines_lost": 0, "backup_0": 0, "backups": 0, "wait_blocked": 0, "stuck_blocked99": 0, "rev_uturn": 0, "rev_other": 0,
          "virtual_frames": 0, "status_frames": 0, "off_track": 0, "off_max_m": 0.0}
    while r.has_next():
        t, d, ts = r.read_next()
        if t == "/sim/ground_truth":
            m = deserialize_message(d, get_message(ty[t])); pos = (m.pose.pose.position.x, m.pose.pose.position.y)
            n_gt += 1
            if n_gt % 5 == 0:      # a corner of the car past the center of a white line = one off-track event
                q = m.pose.pose.orientation; yaw = 2 * math.atan2(q.z, q.w); c, sn = math.cos(yaw), math.sin(yaw)
                over = max(abs(lat) - HWS[k] for s_, lat, k in (proj(pos[0] + c * dx - sn * dy, pos[1] + sn * dx + c * dy) for dx, dy in OUTLINE))
                if over > 0 and not off_on: ev["off_track"] += 1
                if over > 0: ev["off_max_m"] = max(ev["off_max_m"], over)
                off_on = over > 0
        elif t == "/ackermann_cmd":
            v = deserialize_message(d, get_message(ty[t])).drive.speed
            rv = v < -0.05
            if rv and not rev_prev and pos is not None:
                s = s_of(*pos)
                ev["rev_uturn" if UTURN[0] <= s <= UTURN[1] else "rev_other"] += 1
            rev_prev = rv
        elif t == "/planner/state":
            w = json.loads(deserialize_message(d, get_message(ty[t])).data).get("why", "")
            if w != last_why:
                if w.startswith("no track lines ahead"): ev["lines_lost"] += 1
                if w.startswith("backed up 0.00"): ev["backup_0"] += 1
                if w.startswith("stuck ("): ev["backups"] += 1
                if w.startswith("stuck (blocked 99"): ev["stuck_blocked99"] += 1
                if w.startswith("blocked: waiting") and not last_why.startswith("blocked: waiting"): ev["wait_blocked"] += 1
            last_why = w
        elif t == "/costmap/status":
            s = json.loads(deserialize_message(d, get_message(ty[t])).data)
            ev["status_frames"] += 1
            ev["virtual_frames"] += int(s.get("virtual_cells", 0) > 0)
    return ev


print("| run | laps | reversals per lap | rev/min | in U-turn | full lock % | min radius m | off-track (worst) | obstacle stops | lines lost | backups (0.00 m) | blocked: waiting | end |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    run = run.rstrip("/")
    lp = json.load(open(os.path.join(run, "laps.json")))
    mt = json.load(open(os.path.join(run, "metrics", "metrics.json")))[0]
    ev = events(run)
    off = f"{ev['off_track']} ({100 * ev['off_max_m']:.0f} cm)" if ev["off_track"] else "0"
    per_lap = [l["reversals"] for l in lp["laps"]]
    end = lp["end"] if lp["end"] != "done" else "all laps done"
    print(f"| {os.path.basename(run)} | {lp['laps_completed']} | {per_lap} | {mt['reversals_per_min']:.1f} | {ev['rev_uturn']} | "
          f"{mt['full_lock_pct']:.0f} | {mt['true_min_turn_radius_m']:.2f} | {off} | {mt['obstacle_stops']} | {ev['lines_lost']} | "
          f"{ev['backups']} ({ev['backup_0']}) | {ev['wait_blocked']} | {end}"
          + (f"; virtual lines in {100 * ev['virtual_frames'] / max(1, ev['status_frames']):.0f}% of costmap updates" if ev["virtual_frames"] else "") + " |")
