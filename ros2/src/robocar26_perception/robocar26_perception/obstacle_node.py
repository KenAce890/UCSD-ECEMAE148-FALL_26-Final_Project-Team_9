"""
Obstacle node: where things are, which are in the car's path, and how fast the car may go.

Inputs: /oak/nn/detections + /oak/nn/instances (model on the camera), /oak/stereo/image_raw (aligned depth),
        /oak/rgb/camera_info, TF base_link <- camera, /ackermann_cmd (current steering: the path bends with it)
Outputs:
  /speed_limit           Float32 m/s, every depth frame (drive_gate caps forward speed with it; 99 = no limit)
  /obstacles/state       String: "clear", "slow: obstacle 0.40 m", "STOP: person 0.25 m", ...
  /obstacles/detections  vision_msgs/Detection3DArray in base_link (center, size, label, score; bumper distance in id)
  /obstacles/markers     MarkerArray (boxes + labels, red = in the path) for Foxglove / RViz
  /obstacles/floor       String (JSON): the floor plane fitted from depth -> camera height and pitch (calibration help)
                         and "plane" [a, b, c] (floor z = a x + b y + c in base_link) for the costmap
  /obstacles/points      PointCloud2 in base_link: depth points standing above the floor (all of them, not only in
                         the path), every depth frame -> the costmap's obstacle layer
  /obstacles/nearest     String (JSON): nearest thing in the path {"bumper_m", "label", "limit"} -> the planner (backing up)
  http://<car>:8890      the same live view as mycar_obstacle (obstacle_viewer.py on the laptop works unchanged)

Two independent layers, the nearer one wins:
  1. objects from the model (obstacle / person) with their distance from the depth inside their mask
  2. depth guard: ANY depth point standing above the floor in the car's path, even things the model missed
     (needs no model; the floor is fitted from the depth itself, so a camera height/tilt error doesn't fake obstacles)
Distances are from the front bumper. Rules (your numbers): obstacles slow at 1.5 ft, stop at 6 in;
people slow at 2 ft, stop at 1 ft; and never faster than what still stops in time (sqrt(2 * decel * room)).
The room is measured minus speed x (age of the depth frame + latency_s for gate and motor), so it stops AT the distance.
Steering around and backing up are the planner's job (feature 7), not this node's.
"""
import http.server
import json
import math
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
import yaml
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from .yolo_seg import NN_H, NN_W

NO_LIMIT = 99.0


def quat_to_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class ObstacleNode(Node):
    def __init__(self):
        super().__init__("obstacle_node")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.slow_m, self.stop_m = P("slow_m", 0.46), P("stop_m", 0.155)                         # 1.5 ft, 6 in
        self.person_slow_m, self.person_stop_m = P("person_slow_m", 0.61), P("person_stop_m", 0.305)  # 2 ft, 1 ft
        self.lookahead = P("lookahead_m", 1.5)
        self.margin = P("path_margin_m", 0.05)           # added to half the car's width
        self.decel = P("decel", 1.0)                      # m/s² the car can surely brake with
        self.creep = P("creep_speed", 0.15)               # m/s right before the stop distance
        self.slow_speed = P("slow_speed", 0.4)            # m/s at the slow distance
        self.min_moving = P("min_moving_speed", 0.3)     # m/s: slowest the car really drives (= drive_gate/planner min_speed)
        self.min_obstacle_h = P("min_obstacle_height_m", 0.04)   # depth guard: higher than this above the floor
        self.max_obstacle_h = P("max_obstacle_height_m", 0.60)
        self.obstacle_h_per_m = P("obstacle_height_per_m", 0.04)   # + this per m of distance (body roll in corners)
        self.guard_min_points = P("guard_min_points", 12)
        self.guard_min_depth = P("guard_min_depth_m", 0.30)   # closer depth is noise (bottom image edge, low light)
        self.nn_timeout = P("nn_timeout", 0.5)
        self.latency = P("latency_s", 0.12)              # decision -> gate -> motor reacting (the frame's own age is added)
        self.age = 0.0                                    # how old the depth frame being judged is
        self.speed = 0.0
        # a person anywhere near the path (not only straight ahead): the car waits, never squeezes past them.
        # Remembered for person_hold_s, because the model can miss a person for a few frames (more so at night).
        self.person_zone_m = P("person_zone_m", 0.9)      # this far to either side of the car's middle
        self.person_hold_s = P("person_hold_s", 1.5)
        self.person_seen = None                           # (time, bumper distance)
        self.view_port = P("view_port", 8890)
        self.view_hz = P("view_hz", 10.0)
        # depth frames used per second (the camera sends 30): at 15 the speed limit is still 4x fresher than its
        # 0.5 s timeout; at 30 this node took ~15 % of the Nano (bench test 2026-12-07)
        self.max_rate = P("max_rate_hz", 15.0)
        self.last_depth_t = 0.0
        self.dets_t = 0.0                       # last /dets request (obstacle_viewer.py): view info is kept while < 3 s

        geo = yaml.safe_load(open(os.path.join(get_package_share_directory("robocar26_bringup"), "config", "robot.yaml")))
        car = yaml.safe_load(open(os.path.join(get_package_share_directory("robocar26_bringup"), "config", "car.yaml")))
        self.bumper_x = geo["car"]["rear_axle_to_front_bumper"]
        self.half_w = geo["car"]["width"] / 2 + self.margin
        self.wheelbase = car["vesc_to_odom_node"]["ros__parameters"]["wheelbase"]

        self.K = None
        self.R = self.t = None                  # camera -> base_link rotation, translation
        self.floor = None                       # (a, b, c): floor z = a x + b y + c in base_link
        self.steer = 0.0
        self.depths = deque(maxlen=8)           # (stamp, depth image) to pair with model results
        self.nn = None                          # latest (time, objects list)
        self.nn_fps, self.nn_last = 0.0, None
        self.view = {"img": None, "info": {}}
        self.view_t = 0.0
        self.viewers = 0                        # live view clients; the color image is only subscribed while > 0
        self.rgbs = deque(maxlen=6)             # (stamp, Image msg), decoded only for the view
        self.rgb_sub = None

        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(CameraInfo, "oak/rgb/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "oak/stereo/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, "oak/nn/detections", self.on_dets, 10)
        self.create_subscription(Image, "oak/nn/instances", self.on_inst, 10)
        self.create_subscription(AckermannDriveStamped, "ackermann_cmd", lambda m: setattr(self, "steer", m.drive.steering_angle), 10)
        self.create_subscription(Odometry, "odometry/filtered", lambda m: setattr(self, "speed", m.twist.twist.linear.x), 10)
        self.pending = {}                       # stamp -> detections / instances, joined when both arrived
        self.pub_limit = self.create_publisher(Float32, "speed_limit", 10)
        self.pub_state = self.create_publisher(String, "obstacles/state", 10)
        self.pub_det = self.create_publisher(Detection3DArray, "obstacles/detections", 10)
        self.pub_mark = self.create_publisher(MarkerArray, "obstacles/markers", 10)
        self.pub_floor = self.create_publisher(String, "obstacles/floor", 10)
        self.pub_points = self.create_publisher(PointCloud2, "obstacles/points", qos_profile_sensor_data)
        self.pub_nearest = self.create_publisher(String, "obstacles/nearest", 10)
        self.points_range = P("points_range_m", 3.5)
        self.state = ""
        if self.view_port:
            self.start_view_server()
            self.create_timer(1.0, self.view_subscriptions)
        self.get_logger().info(f"obstacle node: path half-width {self.half_w:.2f} m, bumper {self.bumper_x:.2f} m ahead of the rear axle")

    # ------------------------------------------------------------------ inputs
    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)
        self.img_wh = (msg.width, msg.height)

    def camera_pose(self, frame):
        if self.R is None:
            try:
                tr = self.tf.lookup_transform("base_link", frame, rclpy.time.Time()).transform
            except Exception:  # noqa: BLE001  (TF not there yet)
                return False
            self.R = quat_to_mat(tr.rotation)
            self.t = np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        return True

    def points(self, depth_mm, us, vs, scale):
        """pixels (us, vs) of an image `scale` times smaller than the depth/color image -> base_link points [N, 3]."""
        z = depth_mm.astype(np.float32) / 1000.0
        fx, fy, cx, cy = self.K[0, 0] / scale, self.K[1, 1] / scale, self.K[0, 2] / scale, self.K[1, 2] / scale
        cam = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], 1)
        return cam @ self.R.T + self.t

    def height(self, pts):
        """height above the floor: fitted plane if we have one, else base_link z."""
        if self.floor is None:
            return pts[:, 2]
        a, b, c = self.floor
        return (pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)) / math.sqrt(1 + a * a + b * b)

    def path_center(self, x):
        """lateral center of the car's path at distance x ahead of the rear axle, for the current steering."""
        k = math.tan(self.steer) / self.wheelbase
        return 0.5 * k * x * x

    def in_path(self, x, y_lo, y_hi):
        c = self.path_center(x)
        return y_hi >= c - self.half_w and y_lo <= c + self.half_w

    def limit_for(self, d, slow, stop):
        """speed allowed with `d` m of room to the bumper (minus what the car covers before a new limit acts)."""
        d -= max(0.0, self.speed) * (self.latency + self.age)
        if d <= stop:
            return 0.0
        v = math.sqrt(2 * self.decel * (d - stop))
        if d < slow:
            v = min(v, self.creep + (self.slow_speed - self.creep) * (d - stop) / (slow - stop))
        # the car can't move slower than min_moving_speed (the gate and the planner round slower commands up: the
        # motor stalls below it), so a creep limit is really that speed: allow it only while the car can still stop
        # from it in the room left, else stop now. Before (sim 2026-12-08), creep 0.15 became 0.3 at the gate and
        # the limit reached 0 only at the stop distance: the car stopped 2.6-9.6 cm from a barrier instead of 15.5.
        if 0.0 < v < self.min_moving:
            v = self.min_moving if 2 * self.decel * (d - stop) >= self.min_moving ** 2 else 0.0
        return v

    # ------------------------------------------------------------------ depth guard + floor (every depth frame)
    def on_depth(self, msg):
        if self.K is None or not self.camera_pose(msg.header.frame_id):
            return
        depth = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.depths.append((stamp, depth))             # every frame: the model's results pair with these (< 0.1 s)
        now = time.monotonic()
        if self.max_rate > 0 and now - self.last_depth_t < 0.9 / self.max_rate:
            return                                      # the point processing below only max_rate times a second
        self.last_depth_t = now
        self.age = min(0.5, max(0.0, self.get_clock().now().nanoseconds * 1e-9 - stamp))
        s = max(1, msg.width // 160)                     # ~160x100 points
        d = depth[::s, ::s]
        vs, us = np.nonzero((d > 100) & (d < 4000))
        if len(us) < 50:
            self.publish_limit(None, stamp)
            return
        dv = d[vs, us]
        pts = self.points(dv, us.astype(np.float32), vs.astype(np.float32), s)
        if self.floor is None or time.monotonic() - getattr(self, "fit_t", 0.0) > 0.5:   # the floor doesn't move fast
            self.fit_t = time.monotonic()
            self.fit_floor(pts)
        h = self.height(pts)
        # the plane is fitted ~2x a second and smoothed: in corners the body rolls 2-4 deg, so floor far to the side
        # reads several cm "high" (3 deg at 1.5 m = 8 cm). Far away a point must stand higher to count.
        hmin = np.maximum(self.min_obstacle_h, self.obstacle_h_per_m * np.hypot(pts[:, 0], pts[:, 1]))
        ahead = pts[:, 0] - self.bumper_x
        c = 0.5 * math.tan(self.steer) / self.wheelbase * pts[:, 0] ** 2
        sel = (h > hmin) & (h < self.max_obstacle_h) & (ahead > -0.05) & (ahead < self.lookahead) & \
              (np.abs(pts[:, 1] - c) < self.half_w) & (dv > 1000.0 * self.guard_min_depth)
        guard = None
        if sel.sum() >= self.guard_min_points:
            a = np.sort(ahead[sel])
            near = a[self.guard_min_points - 1]          # the nearest distance with enough points behind it (not noise)
            guard = max(0.0, float(near))
        self.guard = guard
        keep = (h > hmin) & (h < self.max_obstacle_h) & (pts[:, 0] < self.bumper_x + self.points_range) & (np.abs(pts[:, 1]) < 2.5)
        hdr = msg.header.__class__(stamp=msg.header.stamp, frame_id="base_link")
        self.pub_points.publish(point_cloud2.create_cloud_xyz32(hdr, pts[keep].astype(np.float32)))
        self.publish_limit(guard, stamp)

    def fit_floor(self, pts):
        """RANSAC plane through the points near z = 0 ahead of the car; smoothed over time."""
        cand = pts[(np.abs(pts[:, 2]) < 0.10) & (pts[:, 0] > self.bumper_x) & (pts[:, 0] < self.bumper_x + 2.0)]
        if len(cand) < 200:
            return
        rng = np.random.default_rng()
        best, best_n = None, 0
        for _ in range(25):
            p = cand[rng.choice(len(cand), 3, replace=False)]
            A = np.c_[p[:, 0], p[:, 1], np.ones(3)]
            try:
                abc = np.linalg.solve(A, p[:, 2])
            except np.linalg.LinAlgError:
                continue
            if abs(abc[0]) > 0.2 or abs(abc[1]) > 0.2:      # floors aren't steeper than ~11°
                continue
            n = int((np.abs(cand[:, 2] - (abc[0] * cand[:, 0] + abc[1] * cand[:, 1] + abc[2])) < 0.015).sum())
            if n > best_n:
                best, best_n = abc, n
        if best is None or best_n < 0.4 * len(cand):
            return
        inl = cand[np.abs(cand[:, 2] - (best[0] * cand[:, 0] + best[1] * cand[:, 1] + best[2])) < 0.015]
        abc = np.linalg.lstsq(np.c_[inl[:, 0], inl[:, 1], np.ones(len(inl))], inl[:, 2], rcond=None)[0]
        self.floor = abc if self.floor is None else 0.9 * np.array(self.floor) + 0.1 * abc
        if not hasattr(self, "floor_t") or time.monotonic() - self.floor_t > 1.0:
            self.floor_t = time.monotonic()
            a, b, c0 = self.floor
            cam_h = self.t[2] - (a * self.t[0] + b * self.t[1] + c0)
            self.pub_floor.publish(String(data=json.dumps({
                "camera_height_m": round(float(cam_h), 3), "pitch_error_deg": round(math.degrees(math.atan(a)), 2),
                "roll_error_deg": round(math.degrees(math.atan(b)), 2), "inliers": int(len(inl)),
                "plane": [round(float(a), 5), round(float(b), 5), round(float(c0), 5)],
                "hint": "camera_height_m = lens height above the floor seen by the depth; pitch_error = tilt not in robot.yaml"})))

    # ------------------------------------------------------------------ model objects
    def on_dets(self, msg):
        self.join(msg.header.stamp, "dets", msg)

    def on_inst(self, msg):
        self.join(msg.header.stamp, "inst", msg)

    def join(self, st, key, msg):
        k = (st.sec, st.nanosec)
        self.pending.setdefault(k, {})[key] = msg
        if len(self.pending[k]) == 2:
            p = self.pending.pop(k)
            self.on_objects(p["dets"], p["inst"])
        for old in list(self.pending)[:-4]:
            self.pending.pop(old, None)

    def on_objects(self, dets, inst_msg):
        if self.K is None or self.R is None or not self.depths:
            return
        stamp = dets.header.stamp.sec + dets.header.stamp.nanosec * 1e-9
        ds, depth = min(self.depths, key=lambda x: abs(x[0] - stamp))
        if abs(ds - stamp) > 0.1:
            return
        now = time.monotonic()
        if self.nn_last is not None:
            self.nn_fps = 0.9 * self.nn_fps + 0.1 / max(1e-3, now - self.nn_last)
        self.nn_last = now
        inst = np.frombuffer(inst_msg.data, np.uint8).reshape(NN_H, NN_W)
        dep = cv2.resize(depth, (NN_W, NN_H), interpolation=cv2.INTER_NEAREST)
        scale = self.img_wh[0] / NN_W
        objs = []
        for det in dets.detections:
            label = det.results[0].hypothesis.class_id
            o = {"label": label, "score": det.results[0].hypothesis.score, "id": int(det.id),
                 "box": (det.bbox.center.position.x, det.bbox.center.position.y, det.bbox.size_x, det.bbox.size_y)}
            if label == "racetrack":
                objs.append(o)
                continue
            vs, us = np.nonzero(inst == o["id"])
            z = dep[vs, us]
            ok = (z > 60) & (z < 10000)
            if ok.sum() >= 15:
                pts = self.points(z[ok], us[ok].astype(np.float32), vs[ok].astype(np.float32), scale)
                x_near = float(np.percentile(pts[:, 0], 30))       # near face, not the middle
                y_lo, y_hi = (float(v) for v in np.percentile(pts[:, 1], [5, 95]))
                o.update(x=x_near, y_lo=y_lo, y_hi=y_hi, z_top=float(np.percentile(pts[:, 2], 95)))
            elif len(vs) and vs.max() > 0.85 * NN_H and (vs.max() - vs.min()) > 0.3 * NN_H:
                o.update(x=self.bumper_x + 0.05, y_lo=-self.half_w, y_hi=self.half_w, z_top=0.3)   # too close to measure
            if "x" in o:
                o["bumper_m"] = max(0.0, o["x"] - self.bumper_x)
                o["in_path"] = o["bumper_m"] < self.lookahead and self.in_path(o["x"], o["y_lo"], o["y_hi"])
            objs.append(o)
        self.nn = (now, objs)
        self.publish_objects(dets.header, objs)
        self.update_view(depth, objs, inst, stamp)

    # ------------------------------------------------------------------ decision
    def publish_limit(self, guard, stamp):
        limits = []                                       # (speed, text, bumper distance, label)
        nn_fresh = self.nn is not None and time.monotonic() - self.nn[0] < self.nn_timeout
        if nn_fresh:
            for o in self.nn[1]:
                if o.get("in_path"):
                    slow, stop = ((self.person_slow_m, self.person_stop_m) if o["label"] == "person" else (self.slow_m, self.stop_m))
                    limits.append((self.limit_for(o["bumper_m"], slow, stop), f"{o['label']} {o['bumper_m']:.2f} m", o["bumper_m"], o["label"]))
        now = time.monotonic()
        if nn_fresh:
            ps = [o["bumper_m"] for o in self.nn[1] if o["label"] == "person" and "bumper_m" in o and
                  o["bumper_m"] < self.lookahead and o["y_lo"] < self.person_zone_m and o["y_hi"] > -self.person_zone_m]
            if ps:
                self.person_seen = (now, min(ps))
        person_m = NO_LIMIT
        if self.person_seen is not None and now - self.person_seen[0] < self.person_hold_s:
            t_seen, d_seen = self.person_seen
            person_m = max(0.0, d_seen - max(0.0, self.speed) * (now - t_seen))    # held: minus what the car drove
            limits.append((self.limit_for(person_m, self.person_slow_m, self.person_stop_m),
                           f"person {person_m:.2f} m (near the path)", person_m, "person"))
        if guard is not None:
            limits.append((self.limit_for(guard, self.slow_m, self.stop_m), f"something {guard:.2f} m (depth)", guard, "depth"))
        v, why, dist, label = min(limits) if limits else (NO_LIMIT, "", NO_LIMIT, "")
        if limits and any(l[3] == "person" and l[2] <= self.person_slow_m for l in limits):
            label = "person"                              # a person close by: the planner waits instead of backing up
        self.pub_limit.publish(Float32(data=float(v)))
        self.pub_nearest.publish(String(data=json.dumps({"bumper_m": round(float(dist), 3), "label": label, "limit": round(float(v), 3),
                                                             "person_m": round(float(person_m), 3)})))
        state = "clear" if v >= NO_LIMIT else ("STOP: " if v == 0.0 else f"slow {v:.2f} m/s: ") + why
        if not nn_fresh:
            state += "  (model not running: depth only)"
        if state != self.state:
            self.state = state
            self.pub_state.publish(String(data=state))

    def publish_objects(self, header, objs):
        arr, marks = Detection3DArray(), MarkerArray()
        arr.header.stamp, arr.header.frame_id = header.stamp, "base_link"
        marks.markers.append(Marker(action=Marker.DELETEALL))
        for i, o in enumerate(o for o in objs if "x" in o):
            d = Detection3D()
            d.header = arr.header
            d.id = f"{o['label']} {o['bumper_m']:.2f} m{' IN PATH' if o['in_path'] else ''}"
            d.bbox.center.position.x = o["x"] + 0.05
            d.bbox.center.position.y = (o["y_lo"] + o["y_hi"]) / 2
            d.bbox.center.position.z = o["z_top"] / 2
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = 0.1, max(0.02, o["y_hi"] - o["y_lo"]), max(0.02, o["z_top"])
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = o["label"], float(o["score"])
            d.results.append(h)
            arr.detections.append(d)
            m = Marker(header=arr.header, ns="obstacles", id=i, type=Marker.CUBE, action=Marker.ADD)
            m.pose.position, m.pose.orientation.w = d.bbox.center.position, 1.0
            m.scale.x, m.scale.y, m.scale.z = d.bbox.size.x, d.bbox.size.y, d.bbox.size.z
            m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 0.1, 0.1, 0.8) if o["in_path"] else (1.0, 0.6, 0.0, 0.6)
            t = Marker(header=arr.header, ns="labels", id=i, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD, text=d.id)
            t.pose.position = Point(x=d.bbox.center.position.x, y=d.bbox.center.position.y, z=o["z_top"] + 0.1)
            t.pose.orientation.w, t.scale.z = 1.0, 0.06
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            marks.markers += [m, t]
        self.pub_det.publish(arr)
        self.pub_mark.publish(marks)

    # ------------------------------------------------------------------ live view (same as mycar_obstacle)
    def view_subscriptions(self):
        """Color frames cost ~23 MB/s to receive in Python: only while someone watches the live view."""
        if self.viewers > 0 and self.rgb_sub is None:
            self.rgb_sub = self.create_subscription(Image, "oak/rgb/image_raw",
                                                    lambda m: self.rgbs.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m)),
                                                    qos_profile_sensor_data)
        elif self.viewers <= 0 and self.rgb_sub is not None:
            self.destroy_subscription(self.rgb_sub)
            self.rgb_sub = None
            self.rgbs.clear()

    def view_color(self, stamp):
        """The color frame the model saw (same stamp), else the newest; at the model's 416x256, or None."""
        if not self.rgbs:
            return None
        st, m = min(self.rgbs, key=lambda x: abs(x[0] - stamp))
        if abs(st - stamp) > 0.2:
            st, m = self.rgbs[-1]
        if m.encoding not in ("bgr8", "rgb8"):
            return None
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        if m.encoding == "rgb8":
            img = img[:, :, ::-1]
        return cv2.resize(img, (NN_W, NN_H), interpolation=cv2.INTER_AREA)

    def update_view(self, depth, objs, inst, stamp=0.0):
        now = time.monotonic()
        if not self.view_port or now - self.view_t < 1.0 / self.view_hz:
            return
        if self.viewers <= 0 and now - self.dets_t > 3.0:     # nobody watching: don't draw (saves CPU while driving)
            return
        self.view_t = now
        dcol = cv2.applyColorMap(cv2.convertScaleAbs(cv2.resize(depth, (NN_W, NN_H), interpolation=cv2.INTER_NEAREST),
                                                     alpha=255 / 3000.0), cv2.COLORMAP_TURBO)
        dcol[cv2.resize(depth, (NN_W, NN_H), interpolation=cv2.INTER_NEAREST) == 0] = 0
        colors = {"obstacle": (0, 165, 255), "person": (0, 0, 255), "racetrack": (80, 200, 80)}
        color = self.view_color(stamp)
        if color is None:                       # no color frames (yet): masks on gray, as before
            left = np.full((NN_H, NN_W, 3), 40, np.uint8)
            for o in objs:
                left[inst == o["id"]] = colors.get(o["label"], (255, 255, 255))
        else:                                   # color image with the masks see-through on top
            paint = color.copy()
            for o in objs:
                paint[inst == o["id"]] = colors.get(o["label"], (255, 255, 255))
            left = cv2.addWeighted(color, 0.55, paint, 0.45, 0)
            for o in objs:                      # mask outlines so each object's edge is clear
                cs, _ = cv2.findContours((inst == o["id"]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(left, cs, -1, colors.get(o["label"], (255, 255, 255)), 1)
        for o in objs:
            if o["label"] == "racetrack":       # class name on the track mask (no box)
                vs, us = np.nonzero(inst == o["id"])
                if len(vs):
                    p = (int(np.median(us)) - 30, int(np.percentile(vs, 70)))
                    cv2.putText(left, f"racetrack {o['score']:.2f}", p, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(left, f"racetrack {o['score']:.2f}", p, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                continue
            cx, cy, w, h = (v * NN_W / self.img_wh[0] for v in o["box"])
            x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            col = (0, 0, 255) if o.get("in_path") else (255, 255, 255)
            cv2.rectangle(left, (x1, y1), (x2, y2), col, 2 if o.get("in_path") else 1)
            txt = f"{o['label']} {o['bumper_m']:.2f}m {o['bumper_m'] / 0.0254:.0f}in" if "bumper_m" in o else f"{o['label']} ?"
            txt = f"{txt} ({o['score']:.2f})"
            cv2.putText(left, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(left, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
        cv2.putText(left, self.state[:60], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(left, self.state[:60], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        img = np.hstack([left, dcol])
        info = {"t": time.time(), "state": self.state, "model_fps": round(self.nn_fps, 1),
                "dets": [{"label": o["label"], "score": round(float(o["score"]), 2), "bumper_m": round(o["bumper_m"], 3),
                          "in_path": bool(o["in_path"]), "on_track": True, "x_m": round(-(o["y_lo"] + o["y_hi"]) / 2, 3)}
                         for o in objs if "bumper_m" in o]}
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.view_cv:
            self.view["img"], self.view["info"], self.view["seq"] = jpg.tobytes(), info, self.view.get("seq", 0) + 1
            self.view_cv.notify_all()

    def start_view_server(self):
        self.view_cv = threading.Condition()
        node = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/dets"):
                    node.dets_t = time.monotonic()
                    body = json.dumps(node.view["info"]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seq = -1
                with node.view_cv:
                    node.viewers += 1
                try:
                    while True:
                        with node.view_cv:
                            node.view_cv.wait_for(lambda: node.view.get("seq", 0) != seq, timeout=2.0)
                            seq, jpg = node.view.get("seq", 0), node.view["img"]
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with node.view_cv:
                        node.viewers -= 1

        srv = http.server.ThreadingHTTPServer(("0.0.0.0", self.view_port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.get_logger().info(f"live view on http://<car>:{self.view_port}  (python obstacle_viewer.py on the laptop)")


def main():
    rclpy.init()
    node = ObstacleNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
