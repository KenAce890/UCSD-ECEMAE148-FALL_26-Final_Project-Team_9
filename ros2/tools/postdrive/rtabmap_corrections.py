#!/usr/bin/env python3
"""After an offline RTAB-Map pass over a drive: the EKF's drift at every RTAB-Map keyframe.

    rtabmap_corrections.py graph GRAPH.json              while RTAB-Map still runs (this ROS domain): its final graph
    rtabmap_corrections.py corr DB.db GRAPH.json OUT.json  after RTAB-Map stopped (it writes the last nodes on exit)

Step 1 asks the running rtabmap node for its final, loop-closed graph (get_map_data, optimized, graph only). Step 2
reads each keyframe's stamp and the EKF odometry pose RTAB-Map used for it from the database (Node table), and writes the
correction map -> odom = T_map_base(optimized) * inv(T_odom_base(EKF)) per keyframe, in x, y, yaw (RTAB-Map runs
Reg/Force3DoF: the car on a flat floor). Also prints how many loop closures were found: none = nothing to correct.
"""
import json, math, sqlite3, struct, sys, time
import rclpy
from rclpy.node import Node


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def graph(out):
    from rtabmap_msgs.srv import GetMap
    rclpy.init(); n = Node("postdrive_graph")
    def find():
        return [nm for nm, types in n.get_service_names_and_types() if nm.endswith("get_map_data") and "rtabmap_msgs/srv/GetMap" in types]
    names, t0 = find(), time.time()
    while not names and time.time() - t0 < 20:
        rclpy.spin_once(n, timeout_sec=0.5); names = find()
    if not names:
        sys.exit("no rtabmap get_map_data service on this ROS domain")
    cli = n.create_client(GetMap, names[0]); cli.wait_for_service(timeout_sec=10)
    req = GetMap.Request(); req.global_map = True; req.optimized = True; req.graph_only = True
    fut = cli.call_async(req); rclpy.spin_until_future_complete(n, fut, timeout_sec=180)
    if fut.result() is None:
        sys.exit("get_map_data did not answer")
    g = fut.result().data.graph
    kinds = {}
    for l in g.links:
        kinds[str(l.type)] = kinds.get(str(l.type), 0) + 1
    poses = {str(int(i)): [p.position.x, p.position.y, yaw_of(p.orientation)] for i, p in zip(g.poses_id, g.poses)}
    json.dump({"poses": poses, "links": kinds}, open(out, "w"))
    # rtabmap Link types: 0 neighbor, 1 global loop closure, 2 local (space), 3 local (time), 4 user, ...
    print(f"graph: {len(poses)} keyframes, loop closures {kinds.get('1', 0)} global + {kinds.get('2', 0)} local (links by type {kinds})")


def corr(db, gpath, out):
    G = json.load(open(gpath)); opt = {int(k): v for k, v in G["poses"].items()}
    con = sqlite3.connect(db)
    rows = con.execute("SELECT id, stamp, pose FROM Node").fetchall()
    corr = []
    for i, stamp, blob in rows:
        if i not in opt or blob is None or len(blob) < 48:
            continue
        m = struct.unpack("12f", blob[:48])               # odometry pose, 3x4 row-major
        ox, oy, oyaw = m[3], m[7], math.atan2(m[4], m[0])
        mx, my, myaw = opt[i]
        cyaw = myaw - oyaw                                 # C = T_map_base * inv(T_odom_base), 2D
        c, s = math.cos(cyaw), math.sin(cyaw)
        corr.append([stamp, mx - (c * ox - s * oy), my - (s * ox + c * oy), math.atan2(math.sin(cyaw), math.cos(cyaw))])
    corr.sort()
    loops = G["links"].get("1", 0) + G["links"].get("2", 0)
    json.dump({"loop_closures": loops, "links": G["links"], "keyframes": len(opt), "corrections": corr}, open(out, "w"))
    if corr:
        mag = [math.hypot(x, y) for _, x, y, _ in corr]
        print(f"corrections for {len(corr)} of {len(rows)} keyframes; at the end {mag[-1]:.2f} m / "
              f"{math.degrees(corr[-1][3]):.1f} deg, largest {max(mag):.2f} m; loop closures {loops}")
    else:
        print(f"no corrections (graph {len(opt)} keyframes, database {len(rows)} nodes)")


def main():
    if sys.argv[1] == "graph":
        graph(sys.argv[2])
    else:
        corr(sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
