"""Fit the real car's steering and speed response from AUTO bags, for the sim car model.
  steering: EKF yaw rate (gyro) vs v * tan(delta) / L with delta = the commanded steering passed through
            a dead time + rate limit (servo slew) -> best dead time / slew rate / effective gain
  speed:    EKF forward speed vs commanded speed through dead time + first-order lag
usage: fit_dynamics.py BAG [BAG ...]"""
import sys
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

L = 0.26
def load(bag):
    cmd, od = [], []
    with AnyReader([Path(bag)], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as r:
        cons = [c for c in r.connections if c.topic in ("/ackermann_cmd", "/odometry/filtered")]
        for c, t, raw in r.messages(connections=cons):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/ackermann_cmd": cmd.append((t * 1e-9, m.drive.speed, m.drive.steering_angle))
            else: od.append((t * 1e-9, m.twist.twist.linear.x, m.twist.twist.angular.z))
    return np.array(cmd), np.array(od)

def servo(t, d, dead, rate):
    out = np.zeros_like(d); cur = d[0]
    dd = np.interp(t - dead, t, d)
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        cur += np.clip(dd[i] - cur, -rate * dt, rate * dt); out[i] = cur
    return out

def lag(t, v, dead, tau):
    out = np.zeros_like(v); cur = 0.0
    vv = np.interp(t - dead, t, v)
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]; cur += (vv[i] - cur) * min(1, dt / tau); out[i] = cur
    return out

T, CMD_V, CMD_D, V, W = [], [], [], [], []
for b in sys.argv[1:]:
    cmd, od = load(b)
    if len(cmd) < 100 or len(od) < 100: continue
    t = np.arange(max(cmd[0, 0], od[0, 0]) + 1, min(cmd[-1, 0], od[-1, 0]) - 1, 0.02)
    T.append(t); CMD_V.append(np.interp(t, cmd[:, 0], cmd[:, 1])); CMD_D.append(np.interp(t, cmd[:, 0], cmd[:, 2]))
    V.append(np.interp(t, od[:, 0], od[:, 1])); W.append(np.interp(t, od[:, 0], od[:, 2]))

best = None
for dead in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
    for rate in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        errs, num, den = [], 0, 0
        for t, cv, cd, v, w in zip(T, CMD_V, CMD_D, V, W):
            d = servo(t, cd, dead, rate)
            pred = v * np.tan(d) / L
            mov = v > 0.15
            num += np.sum(pred[mov] * w[mov]); den += np.sum(pred[mov] ** 2)
            errs.append((pred[mov], w[mov]))
        g = num / den                                  # effective gain: yaw rate / bicycle prediction
        rms = np.sqrt(np.mean(np.concatenate([(g * p - ww) ** 2 for p, ww in errs])))
        if best is None or rms < best[0]: best = (rms, dead, rate, g)
rms, dead, rate, g = best
print(f"steering: dead time {dead:.2f} s, slew {rate:.1f} rad/s; yaw rate = {g:.3f} x v tan(delta)/L "
      f"(-> full-lock radius {L / np.tan(0.300) / g:.2f} m from the gyro + wheel speed); rms {rms:.3f} rad/s")
best = None
for dead in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
    for tau in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        e = np.concatenate([lag(t, cv, dead, tau) - v for t, cv, v in zip(T, CMD_V, V)])
        r = np.sqrt(np.mean(e ** 2))
        if best is None or r < best[0]: best = (r, dead, tau)
print(f"speed: dead time {best[1]:.2f} s, lag tau {best[2]:.2f} s, rms {best[0]:.3f} m/s")
