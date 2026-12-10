#!/usr/bin/env python3
"""costmap_log.py OUT.npz MAX_S: every 0.5 s of drive time, the local costmap + the walls grid + the car's EKF pose (odom)."""
import sys, time, math, numpy as np, rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Odometry
OUT, DUR = sys.argv[1], float(sys.argv[2])
st = {"walls": None, "odom": None, "last": 0.0, "t_new": time.time()}; F = []
def grid(m):
    return np.array(m.data, np.int8).reshape(m.info.height, m.info.width), (m.info.origin.position.x, m.info.origin.position.y, m.info.resolution)
def on_local(m):
    t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    if t - st["last"] < 0.5 or st["odom"] is None or st["walls"] is None: return
    st["last"] = t; st["t_new"] = time.time()
    g, o = grid(m); w, wo = st["walls"]
    p = st["odom"].pose.pose; q = p.orientation
    F.append((t, g, o, w, wo, (p.position.x, p.position.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))))
rclpy.init(); n = Node("costmap_log")
n.create_subscription(OccupancyGrid, "/costmap/local", on_local, 10)
n.create_subscription(OccupancyGrid, "/costmap/walls", lambda m: st.__setitem__("walls", grid(m)), 10)
n.create_subscription(Odometry, "/odometry/filtered", lambda m: st.__setitem__("odom", m), 50)
t0 = time.time()
try:
    while time.time() - t0 < DUR and (not F or time.time() - st["t_new"] < 20): rclpy.spin_once(n, timeout_sec=0.2)
except KeyboardInterrupt: pass
np.savez_compressed(OUT, t=np.array([f[0] for f in F]), local=np.stack([f[1] for f in F]), lo=np.array([f[2] for f in F]),
                    walls=np.stack([f[3] for f in F]), wo=np.array([f[4] for f in F]), pose=np.array([f[5] for f in F]))
print("frames", len(F))
