"""Driving metrics from robocar26 bags (real car or sim), so both are measured the same way.
usage: bag_metrics.py OUT_DIR BAG [BAG ...]
Per bag: drive time, reversals/min, share of moving time at full steering lock, speed and |steer| in tight turns,
tightest turn radius (odometry), planner 'why' counts, motor stall check (VESC), and a path plot with reversals."""
import json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

MAX_STEER, ERPM_GAIN = 0.300, 4480.0          # car.yaml
FULL_LOCK = 0.29                              # |steer| at or above this = full lock
TIGHT_R = 1.2                                 # turns tighter than this radius (m) count as "tight"

def load(bag):
    d = {k: [] for k in ("cmd", "odom", "state", "en", "vesc", "motor_cmd", "truth")}
    with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
        want = {"/ackermann_cmd", "/odometry/filtered", "/planner/state", "/autonomy/enable", "/sensors/core", "/commands/motor/speed", "/sim/ground_truth"}
        cons = [c for c in r.connections if c.topic in want]
        for c, t, raw in r.messages(connections=cons):
            m = r.deserialize(raw, c.msgtype); t = t * 1e-9
            if c.topic == "/ackermann_cmd": d["cmd"].append((t, m.drive.speed, m.drive.steering_angle))
            elif c.topic == "/odometry/filtered":
                q = m.pose.pose.orientation
                d["odom"].append((t, m.pose.pose.position.x, m.pose.pose.position.y, 2 * np.arctan2(q.z, q.w),
                                  m.twist.twist.linear.x, m.twist.twist.angular.z))
            elif c.topic == "/sim/ground_truth":
                d["truth"].append((t, m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x, m.twist.twist.angular.z))
            elif c.topic == "/planner/state": d["state"].append((t, json.loads(m.data)))
            elif c.topic == "/autonomy/enable": d["en"].append((t, m.data))
            elif c.topic == "/sensors/core": d["vesc"].append((t, m.state.speed))
            elif c.topic == "/commands/motor/speed": d["motor_cmd"].append((t, m.data))
    return d

def metrics(name, d, out):
    R = {"bag": name}
    cmd = np.array(d["cmd"]) if d["cmd"] else np.zeros((0, 3))
    od = np.array(d["odom"]) if d["odom"] else np.zeros((0, 6))
    st = d["state"]
    R["auto"] = len(st) > 50
    if len(cmd):
        t, v, s = cmd.T
        dt = np.clip(np.diff(t, append=t[-1]), 0, 0.2)
        moving = np.abs(v) > 0.05
        drive_t = dt[moving].sum()
        R["drive_min"] = drive_t / 60
        fwd = v > 0.05
        rev_start = (v[1:] < -0.05) & (v[:-1] >= -0.05)
        # count a reversal once per back-up (ignore re-triggers within 1 s)
        rt = t[1:][rev_start]; rt = rt[np.insert(np.diff(rt) > 1.0, 0, True)] if len(rt) else rt
        R["reversals"] = int(len(rt)); R["reversals_per_min"] = len(rt) / max(drive_t / 60, 1e-6)
        R["full_lock_pct"] = 100 * dt[fwd & (np.abs(s) >= FULL_LOCK)].sum() / max(dt[fwd].sum(), 1e-6)
        R["cmd_speed_fwd_median"] = float(np.median(v[fwd])) if fwd.any() else 0
        R["reversal_times"] = rt.tolist()
    if len(od) > 10:
        t, x, y, yaw, vx, wz = od.T
        k = max(1, int(round(0.5 / np.median(np.diff(t)))))           # 0.5 s smoothing
        sm = lambda a: np.convolve(a, np.ones(k) / k, mode="same")
        vs, ws = sm(vx), sm(wz)
        ok = vs > 0.12
        rad = np.where(ok & (np.abs(ws) > 1e-3), np.abs(vs / np.where(np.abs(ws) > 1e-3, ws, 1)), np.inf)
        tight = ok & (rad < TIGHT_R)
        R["min_turn_radius_m"] = float(np.percentile(rad[ok], 1)) if ok.sum() > 20 else None
        R["tight_turn_s"] = float(np.clip(np.diff(t, append=t[-1]), 0, 0.2)[tight].sum())
        R["odom_speed_tight_median"] = float(np.median(vs[tight])) if tight.any() else None
        R["odom_speed_fwd_median"] = float(np.median(vs[ok])) if ok.any() else None
        if len(cmd):                                                  # commanded |steer| during tight turns
            sc = np.interp(t, cmd[:, 0], cmd[:, 2])
            R["steer_tight_median"] = float(np.median(np.abs(sc[tight]))) if tight.any() else None
            R["full_lock_in_tight_pct"] = float(100 * np.mean(np.abs(sc[tight]) >= FULL_LOCK)) if tight.any() else None
        R["path_len_m"] = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    if st:
        R["why"] = dict(Counter(s.get("why", "")[:40] for _, s in st).most_common(8))
        R["modes"] = dict(Counter(s.get("mode", "") for _, s in st))
        # obstacle stops: the planner going into a stop/back-up for something in the way (person, blocked, stuck)
        stops, last = [], -1e9
        for t_, s_ in st:
            w = s_.get("why", "")
            if w.startswith(("person", "blocked", "stuck")) and t_ - last > 1.0:
                if not stops or t_ - stops[-1] > 3.0: stops.append(t_)
            if w.startswith(("person", "blocked", "stuck")): last = t_
        R["obstacle_stops"] = len(stops)
    if len(d["truth"]) > 10:                                           # sim only: the true path
        tr = np.array(d["truth"]); t, x, y, vx, wz = tr.T
        ok = vx > 0.12
        rad = np.where(ok & (np.abs(wz) > 1e-3), np.abs(vx / np.where(np.abs(wz) > 1e-3, wz, 1)), np.inf)
        R["true_min_turn_radius_m"] = float(np.percentile(rad[ok], 1)) if ok.sum() > 20 else None
        R["true_path_len_m"] = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    if d["vesc"] and d["motor_cmd"]:                                   # stall: commanded vs measured motor speed
        vt = np.array(d["vesc"]); mc = np.array(d["motor_cmd"])
        meas = np.interp(mc[:, 0] + 0.3, vt[:, 0], vt[:, 1])            # measured 0.3 s later
        bins = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.45)]
        R["stall"] = {f"{a:.1f}-{b:.1f} m/s": (float(np.mean(np.abs(meas[(mc[:, 1] / ERPM_GAIN >= a) & (mc[:, 1] / ERPM_GAIN < b)]) /
                                                         np.maximum(mc[(mc[:, 1] / ERPM_GAIN >= a) & (mc[:, 1] / ERPM_GAIN < b), 1], 1) < 0.3))
                                              if ((mc[:, 1] / ERPM_GAIN >= a) & (mc[:, 1] / ERPM_GAIN < b)).sum() > 20 else None)
                       for a, b in bins}
    # plot: path coloured by |steer| (red = full lock), reversals as black x
    if len(od) > 10:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 8))
        sc = np.interp(od[:, 0], cmd[:, 0], np.abs(cmd[:, 2])) if len(cmd) else np.zeros(len(od))
        ax.scatter(od[:, 1], od[:, 2], c=sc, cmap="RdYlGn_r", vmin=0, vmax=MAX_STEER, s=2)
        for rt in R.get("reversal_times", []):
            i = np.searchsorted(od[:, 0], rt); i = min(i, len(od) - 1)
            ax.plot(od[i, 1], od[i, 2], "kx", ms=10, mew=2)
        ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_title(f"{name}: |steer| (red = full lock), x = reversal")
        fig.savefig(os.path.join(out, f"{name}_path.png"), dpi=80); plt.close(fig)
    return R

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    allr = []
    for b in sys.argv[2:]:
        name = os.path.basename(b.rstrip("/"))
        r = metrics(name, load(b), out); r.pop("reversal_times", None); allr.append(r)
        print(json.dumps(r, default=lambda o: round(o, 3) if isinstance(o, float) else str(o)))
    json.dump(allr, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)
