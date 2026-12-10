"""
Costmap node (feature 6): a rolling map around the car of where it may drive.

Layers (each a log-odds grid in the odom frame, 8 x 8 m around the car, 5 cm cells, remembered while the car moves
on, so things in the camera's blind spot right in front of the bumper are still known):
  walls     solid WHITE LINES of the track, found in the color image (bright, not colorful) near the model's
            racetrack mask, projected onto the floor plane fitted from depth (/obstacles/floor).
            Pixels whose depth says "something is standing here" are not floor, so a white box isn't a line.
  obstacles depth points standing above the floor (/obstacles/points from the obstacle node)
  off-track floor the camera sees that the model says is not track
Every floor cell the camera sees clearly counts as "free" evidence for walls and obstacles there, so moved
obstacles and wrong lines fade.

Outputs:
  /costmap/local   OccupancyGrid (odom): 100 = wall/obstacle, 99 = the car's center can't be here (closer than
                   half the car's width + margin), 1-98 = getting close, 70 = off the track, 0 = free, -1 = unknown
  /costmap/walls   OccupancyGrid (odom): lines only, 100 / 0 / -1 (the planner finds the track's middle from it)
  http://<car>:8891  live view for tuning on the track: camera with the found line pixels (red) and the model's
                   track mask (green tint) | the costmap around the car (white free, gray cost, red walls, blue car)
Line map: line evidence is also kept in the map frame (SLAM) and saved to /data/maps/lines.npz; with
prior_map:=true the saved lines are walls from the start (e.g. lap 2 on, or a new run with map:=localize).
"""
import array
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection2DArray

from robocar26_perception.yolo_seg import NN_H, NN_W

from .common import geometry, raw_stamp, stamp_s, tf_to_rt
from .linefind import floor_lines, pixel_rays, yellow_edges


class Grid:
    """square log-odds grid that follows the car (origin = lower-left corner, in the odom frame)."""

    def __init__(self, size_m, res):
        self.n = int(round(size_m / res))
        self.res = res
        self.ox = self.oy = None
        self.layers = {}

    def add(self, name):
        self.layers[name] = np.zeros((self.n, self.n), np.float32)

    def follow(self, x, y, recenter_m):
        half = self.n * self.res / 2
        if self.ox is None:
            self.ox, self.oy = x - half, y - half
            return
        dx, dy = x - (self.ox + half), y - (self.oy + half)
        if abs(dx) < recenter_m and abs(dy) < recenter_m:
            return
        si, sj = int(round(dx / self.res)), int(round(dy / self.res))
        if abs(si) >= self.n or abs(sj) >= self.n:    # a pose jump past the grid (EKF / SLAM reset): nothing carries
            for k in self.layers:                      # over; shifting wrapped the slices and killed the node (Isaac
                self.layers[k] = np.zeros_like(self.layers[k])   # 2026-12-09, PC fix 9305296)
            self.ox, self.oy = x - half, y - half
            return
        for k, a in self.layers.items():
            b = np.zeros_like(a)
            src = a[max(0, sj):self.n + min(0, sj), max(0, si):self.n + min(0, si)]
            b[max(0, -sj):max(0, -sj) + src.shape[0], max(0, -si):max(0, -si) + src.shape[1]] = src
            self.layers[k] = b
        self.ox += si * self.res
        self.oy += sj * self.res

    def cells(self, x, y):
        """odom points -> unique flat cell indices inside the grid."""
        i = np.floor((x - self.ox) / self.res).astype(np.int64)
        j = np.floor((y - self.oy) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        return np.unique(j[ok] * self.n + i[ok])


class CostmapNode(Node):
    def __init__(self):
        super().__init__("costmap_node")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.size_m, self.res = P("size_m", 8.0), P("resolution", 0.05)
        self.rate = P("rate", 10.0)
        self.max_range = P("max_range_m", 3.0)
        self.margin = P("margin_m", 0.05)
        # real car 2026-12-09: passed cones by ~1 inch (margin_m is shared with the lines, so it narrows the lane):
        self.obs_extra_px = int(round(P("obstacle_extra_margin_m", 0.0) / self.res))
        self.decay_m = P("cost_decay_m", 0.25)
        self.lf = {"v_min": P("line_v_min", 170), "v_rel": P("line_v_above_track", 45), "s_max": P("line_s_max", 50),
                   "v_min_dark": P("line_v_min_dark", 170), "v_dark_above": P("line_v_dark_above_floor", 35),
                   "v_rel_dark": P("line_v_above_track_dark", 45),
                   "min_len_px": P("line_min_length_px", 20), "track_dilate": P("track_mask_dilate_px", 10),
                   "local_px": P("line_local_px", 31), "max_width_m": P("line_max_width_m", 0.10),
                   "min_len_m": P("line_min_length_m", 0.3), "white_balance": P("line_white_balance", True),
                   "max_range": self.max_range,
                   # the track = 2 solid white lines with the yellow dashed center line between them
                   "yellow_pair": P("line_yellow_pair", True), "track_width_m": P("track_width_m", 1.13),
                   "y_h_min": P("yellow_h_min", 12), "y_h_max": P("yellow_h_max", 40),
                   "y_s_min": P("yellow_s_min", 60), "y_v_min": P("yellow_v_min", 60),
                   "y_s_above": P("yellow_s_above_floor", 35), "y_local_px": P("yellow_local_px", 25),
                   "y_obj_margin_px": P("yellow_object_margin_px", 0),
                   "median_px": P("line_median_px", 3),
                   "y_pair_tol_m": P("yellow_pair_tol_m", 0.22), "y_pair_frac": P("yellow_pair_frac", 0.5)}
        self.offtrack_cost = P("offtrack_cost", 70)
        # outside the track = lethal, by geometry not the model: floor the car cannot reach without crossing a real
        # white line (gaps up to 2 x outside_gap_m closed). Only while the car's side holds recent yellow dashes, so a
        # car already off the track is never walled in out there. (Real car 2026-12-09: the model called the smooth
        # gray sidewalk track, the offtrack layer opened, the car crossed the white line at the building curve.)
        self.outside_on = P("outside_lethal", False)
        self.outside_gap_m = P("outside_gap_m", 0.15)
        self.outside_dash_keep_s = P("outside_dash_keep_s", 10.0)
        self.outside_min_dash = P("outside_min_dash_cells", 3)
        self.car_xy = None
        # the model's obstacle masks into the obstacle layer too (not only the depth points): where each mask meets the
        # floor (its lowest pixel in each column), on the depth-fitted floor plane. For what depth misses: lower than
        # the depth guard's height, or thin stereo depth (low light). People stay out: they are waited for, not
        # steered around. Default off.
        self.model_obstacles = P("model_obstacles", False)
        # a white line not found (faded, dim at night) but the yellow center dashes are: put the missing edge where
        # it must be, half a track width beside the dashes. Short-lived (virtual_line_keep_s), never where a real
        # line is (within virtual_line_clear_m). See linefind.yellow_edges.
        self.virtual_on = P("virtual_lines", False)
        self.virtual_keep_s = P("virtual_line_keep_s", 1.5)
        self.virtual_clear_m = P("virtual_line_clear_m", 0.2)
        self.virtual_extend_m = P("virtual_line_extend_m", 0.4)
        # dash center to white-line center: 0.61 m on the real night frames (line centers 1.22 m apart; track_width_m
        # 1.13 is between the paint's inner edges), 0.63 around the planter U-turn
        self.virtual_offset = P("virtual_line_offset_m", 0.61)
        self.dash_max_len = P("virtual_dash_max_len_m", 0.6)   # longer/wider yellow-ish blobs are not dashes (see
        self.dash_max_w = P("virtual_dash_max_w_m", 0.25)      #   linefind.yellow_edges: orange-brown ground borders)
        self.dash_min_len = P("virtual_dash_min_len_m", 0.05)          # specks shorter than this are not dashes
        self.dash_min_single = P("virtual_dash_min_single_m", 0.15)    # one dash alone sets the direction only this long
        self.dash_near_line = P("virtual_dash_near_line_m", 0.25)
        self.dash_on_track = P("virtual_dash_on_track", True)
        self.img_w = P("image_width", 320)            # work at this width (color is scaled down)
        self.prior_path = P("line_map", "/data/maps/lines.npz")
        self.use_prior = P("prior_map", False)
        self.global_size = P("line_map_size_m", 40.0)
        self.save_every = P("save_every_s", 15.0)
        self.view_port = P("view_port", 8891)
        self.view = {"jpg": None, "seq": 0}
        self.view_t = 0.0
        self.viewers = 0                # live view clients: the view is only drawn while > 0
        self.hit = {"walls": 1.0, "obstacles": 1.0, "offtrack": 0.5}
        self.miss = {"walls": -0.4, "obstacles": -0.6, "offtrack": -0.5}
        self.clamp = {"walls": (-2.0, 3.5), "obstacles": (-2.0, 3.0), "offtrack": (-2.0, 2.0)}
        self.thr = {"walls": 1.5, "obstacles": 1.5, "offtrack": 1.0}

        g = geometry()
        self.bumper_x = g["bumper_x"]
        self.lf["bumper_x"] = self.bumper_x
        self.inscribed = g["width"] / 2 + self.margin
        self.grid = Grid(self.size_m, self.res)
        for k in ("walls", "obstacles", "offtrack", "seen", "virtual", "dash"):
            self.grid.add(k)
        gn = int(self.global_size / self.res)
        self.lines_map = np.zeros((gn, gn), np.float32)      # map frame, centered on the map origin
        self.prior = None
        if self.use_prior and os.path.exists(self.prior_path):
            d = np.load(self.prior_path)
            self.prior = (d["lines"], float(d["res"]), float(d["origin"]))
            self.lines_map = d["lines"].astype(np.float32).copy() if d["lines"].shape == self.lines_map.shape else self.lines_map
            self.get_logger().info(f"prior line map {self.prior_path}: {(self.prior[0] > self.thr['walls']).sum()} line cells")

        self.K = None
        self.R = self.t = None
        self.plane = None
        self.depth = {}                 # stamp -> depth image (same stamps as color, see oak_node)
        self.nn = None                  # (stamp, instances, ids by label)
        self.nn_dets = {}
        self.color = None               # newest (stamp, bgr) not processed yet
        self.points = None              # (stamp, Nx3 base_link)
        self.last_save = time.monotonic()
        self.stats = {"frames": 0, "line_px": 0}

        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(CameraInfo, "oak/rgb/camera_info", self.on_info, qos_profile_sensor_data)
        # images as raw bytes: only the frames used (rate per second) get decoded
        # queue of 1: each tick takes the NEWEST frame. With the default 5 the frames queued while a tick ran
        # (~150 ms) made the costmap 0.4-0.7 s old and the planner (costmap_timeout 0.6 s) refused to drive.
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, "oak/rgb/image_raw", self.on_color, newest, raw=True)
        self.create_subscription(Image, "oak/stereo/image_raw", self.on_depth, qos_profile_sensor_data, raw=True)
        self.create_subscription(Detection2DArray, "oak/nn/detections", self.on_dets, 10)
        self.create_subscription(Image, "oak/nn/instances", self.on_inst, 10)
        self.create_subscription(PointCloud2, "obstacles/points", self.on_points, qos_profile_sensor_data)
        self.create_subscription(String, "obstacles/floor", self.on_floor, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_cost = self.create_publisher(OccupancyGrid, "costmap/local", latched)
        self.pub_walls = self.create_publisher(OccupancyGrid, "costmap/walls", latched)
        self.pub_status = self.create_publisher(String, "costmap/status", 10)
        if self.view_port:
            self.start_view()
        self.create_timer(1.0 / self.rate, self.tick)
        self.create_timer(2.0, self.status)
        self.get_logger().info(f"costmap: {self.grid.n}x{self.grid.n} cells of {self.res} m, car center keeps {self.inscribed:.2f} m from walls")

    # ------------------------------------------------------------------ inputs
    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)
        self.D = np.array(m.d, float) if len(m.d) else None     # the wide lens' distortion (linefind.pixel_rays)
        self.full_wh = (m.width, m.height)
        self.cam_frame = m.header.frame_id

    def on_color(self, b):
        self.color = b

    def on_depth(self, b):
        k = raw_stamp(b)
        self.depth[k] = b
        while len(self.depth) > 6:
            self.depth.pop(next(iter(self.depth)))

    def on_dets(self, m):
        self.nn_dets[(m.header.stamp.sec, m.header.stamp.nanosec)] = m
        while len(self.nn_dets) > 6:
            self.nn_dets.pop(next(iter(self.nn_dets)))

    def on_inst(self, m):
        k = (m.header.stamp.sec, m.header.stamp.nanosec)
        dets = self.nn_dets.get(k)
        if dets is None:
            return
        ids = {"racetrack": [], "obstacle": [], "person": []}
        for d in dets.detections:
            lab = d.results[0].hypothesis.class_id if d.results else ""
            ids.setdefault(lab, []).append(int(d.id))
        inst = np.frombuffer(m.data, np.uint8).reshape(NN_H, NN_W)
        self.nn = (stamp_s(m.header.stamp), inst, ids)

    def on_points(self, m):
        pts = point_cloud2.read_points_numpy(m, field_names=("x", "y", "z")) if m.width * m.height else np.zeros((0, 3))
        self.points = (m.header.stamp, pts)

    def on_floor(self, m):
        d = json.loads(m.data)
        if "plane" in d:
            self.plane = tuple(d["plane"])

    # ------------------------------------------------------------------ geometry
    def lookup(self, target, source, stamp):
        try:
            return self.tf.lookup_transform(target, source, stamp, timeout=rclpy.duration.Duration(seconds=0.03)).transform
        except Exception:  # noqa: BLE001
            try:
                return self.tf.lookup_transform(target, source, rclpy.time.Time()).transform
            except Exception:  # noqa: BLE001
                return None

    # ------------------------------------------------------------------ one camera frame
    def tick(self):
        if self.color is None or self.K is None or self.plane is None:
            return
        cmsg = deserialize_message(self.color, Image)
        stamp = cmsg.header.stamp
        self.color = None
        if self.R is None:
            tr = self.lookup("base_link", cmsg.header.frame_id, rclpy.time.Time())
            if tr is None:
                return
            self.R, self.t = tf_to_rt(tr)
        T = self.lookup("odom", "base_link", stamp)
        if T is None:
            return
        Rw, tw = tf_to_rt(T)
        self.grid.follow(tw[0], tw[1], 1.0)

        w = self.img_w
        h = int(round(cmsg.height * w / cmsg.width))
        bgr = np.frombuffer(cmsg.data, np.uint8).reshape(cmsg.height, cmsg.width, 3)
        small = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        if getattr(self, "_rays_key", None) != (w, h):
            self._rays, self._rays_key = pixel_rays(self.K, self.full_wh, w, h, self.R, self.D), (w, h)
        draw = self.depth.get((stamp.sec, stamp.nanosec))
        dmsg = deserialize_message(draw, Image) if draw is not None else None
        dep = np.frombuffer(dmsg.data, np.uint16).reshape(dmsg.height, dmsg.width) if dmsg is not None else None
        inst, ids = None, {}
        if self.nn is not None and abs(self.nn[0] - stamp_s(stamp)) < 0.3:
            inst, ids = self.nn[1], self.nn[2]
        r = floor_lines(small, dep, inst, ids, self._rays, self.t, self.plane, self.lf)
        P, floor, line, track = r["P"], r["floor"], r["line"], r["track"]
        self.stats["frames"] += 1
        self.stats["line_px"] = int(line.sum())

        Pw = P @ Rw.T + tw                        # odom
        G = self.grid
        seen = G.cells(Pw[floor, 0], Pw[floor, 1])
        hits = G.cells(Pw[line, 0], Pw[line, 1])
        self.update("walls", hits, np.setdiff1d(seen, hits, assume_unique=True))
        if self.points is not None and abs(stamp_s(self.points[0]) - stamp_s(stamp)) < 0.3:
            pts = self.points[1]
            # the points are from their own depth frame (up to 0.3 s apart from this color frame): place them with
            # the car's pose AT THEIR TIME. With this frame's pose, while turning (~0.4 rad/s) walls 2 m away landed
            # ~25 cm off, inside the curve (sim 2026-12-08: phantom obstacles in every curve, the car circled).
            Tp = self.lookup("odom", "base_link", self.points[0])
            Rp, tp = tf_to_rt(Tp) if Tp is not None else (Rw, tw)
            pw = pts @ Rp.T + tp if len(pts) else np.zeros((0, 3))
            oh = G.cells(pw[:, 0], pw[:, 1])
        else:
            oh = np.zeros(0, np.int64)
        if self.model_obstacles and inst is not None and ids.get("obstacle"):
            mo = cv2.resize(np.isin(inst, ids["obstacle"]).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            cols = np.nonzero(mo.any(0))[0]
            if cols.size:
                rows = h - 1 - np.argmax(mo[::-1, cols], axis=0)       # lowest mask pixel per column = on the floor
                q, pb = Pw[rows * w + cols], P[rows * w + cols]
                # floor points in front only (a mask bottom above the horizon "hits the floor" behind the camera)
                bx = self.lf.get("bumper_x", 0.42)
                q = q[np.isfinite(pb).all(1) & (pb[:, 0] > bx - 0.1) & (pb[:, 0] - bx < self.lf.get("max_range", 3.0))]
                if len(q):
                    mc = G.cells(q[:, 0], q[:, 1])
                    self.stats["model_obstacle_cells"] = int(len(mc))
                    oh = np.union1d(oh, mc)
        self.update("obstacles", oh, np.setdiff1d(seen, oh, assume_unique=True))
        if track is not None:
            off = floor & ~r["track_near"] & ~line
            oc = G.cells(Pw[off, 0], Pw[off, 1])
            on = G.cells(Pw[floor & track, 0], Pw[floor & track, 1])
            self.update("offtrack", oc, np.setdiff1d(on, oc, assume_unique=True))
        G.layers["seen"].ravel()[seen] = 1.0
        G.layers["seen"].ravel()[oh] = 1.0
        if self.virtual_on:
            ds = {}
            yel = r.get("yellow")
            # dashes are paint ON the track: with the model's track mask in view, yellow off it is ground beside the
            # track (the stadium sim's orange-brown carpet border made dozens of dash-sized slivers a frame and a
            # virtual line mid-track, 2026-12-09). No mask (weak night model): as before.
            if self.dash_on_track and yel is not None and track is not None and track.mean() > 0.05:
                yel = yel & track
            ed = yellow_edges(P, yel, h, w, self.virtual_offset, extend=self.virtual_extend_m,
                              max_dash_len=self.dash_max_len, max_dash_w=self.dash_max_w, stats=ds,
                              min_dash_len=self.dash_min_len, min_single_len=self.dash_min_single,
                              lines_xy=P[line][::max(1, int(line.sum()) // 1500), :2], near_line=self.dash_near_line)
            self.stats["dashes_kept"] = self.stats.get("dashes_kept", []) + ds.get("kept", [])
            self.stats["dashes_rejected"] = self.stats.get("dashes_rejected", []) + ds.get("rejected", [])
            self.stats["single_dash_rejected"] = self.stats.get("single_dash_rejected", 0) + ds.get("single_rejected", 0)
            self.stats["virtual"] = 0
            if ed is not None:
                e = np.vstack(ed)
                ew = e @ Rw[:2, :2].T + tw[:2]
                vc = G.cells(ew[:, 0], ew[:, 1])
                real = (G.layers["walls"] > self.thr["walls"]).astype(np.uint8)
                k = 2 * int(round(self.virtual_clear_m / self.res)) + 1
                near_real = cv2.dilate(real, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).ravel() > 0
                vc = vc[~near_real[vc]]
                G.layers["virtual"].ravel()[vc] = time.monotonic()      # last time seen as an edge
                self.stats["virtual"] = int(len(vc))
        if self.outside_on:
            yd = r.get("yellow")
            if yd is not None:
                yd = yd.reshape(-1) & floor
                if track is not None and track.mean() > 0.05:
                    yd &= track.reshape(-1)
                if yd.any():
                    G.layers["dash"].ravel()[G.cells(Pw[yd, 0], Pw[yd, 1])] = time.monotonic()
        self.car_xy = (float(tw[0]), float(tw[1]), float(np.arctan2(Rw[1, 0], Rw[0, 0])))
        self.update_line_map(P[line], P[floor & ~line], stamp)
        cost = self.publish(stamp)
        if self.view_port and self.viewers > 0 and time.monotonic() - self.view_t > 0.2:   # only while watched
            self.view_t = time.monotonic()
            try:
                self.update_view(small, line, track, cost, tw, Rw)
            except Exception as e:  # noqa: BLE001  (the view must never stop the costmap)
                self.get_logger().warn(f"view: {e}", throttle_duration_sec=10.0)

    def update(self, layer, hits, misses):
        a = self.grid.layers[layer].ravel()
        a[hits] += self.hit[layer]
        a[misses] += self.miss[layer]
        lo, hi = self.clamp[layer]
        np.clip(a, lo, hi, out=a)

    def update_line_map(self, line_pts, floor_pts, stamp):
        """line evidence in the map frame (SLAM), for the saved line map."""
        T = self.lookup("map", "base_link", stamp)
        if T is None:
            return
        R, t = tf_to_rt(T)
        n = self.lines_map.shape[0]
        half = n * self.res / 2

        def idx(p):
            if not len(p):
                return np.zeros(0, np.int64)
            q = p @ R.T + t
            i = np.floor((q[:, 0] + half) / self.res).astype(np.int64)
            j = np.floor((q[:, 1] + half) / self.res).astype(np.int64)
            ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            return np.unique(j[ok] * n + i[ok])

        hits = idx(line_pts)
        miss = np.setdiff1d(idx(floor_pts[::3]), hits, assume_unique=True)
        a = self.lines_map.ravel()
        a[hits] += self.hit["walls"]
        a[miss] += self.miss["walls"]
        np.clip(a, -2.0, 3.5, out=a)
        if time.monotonic() - self.last_save > self.save_every:
            self.save()

    def save(self):
        self.last_save = time.monotonic()
        try:
            os.makedirs(os.path.dirname(self.prior_path), exist_ok=True)
            tmp = self.prior_path + ".tmp.npz"
            np.savez_compressed(tmp, lines=self.lines_map.astype(np.float16), res=self.res,
                                origin=-self.lines_map.shape[0] * self.res / 2)
            os.replace(tmp, self.prior_path)
        except OSError as e:
            self.get_logger().warn(f"can't save the line map: {e}")

    def prior_walls(self, stamp):
        """saved lines (map frame) sampled into the local grid via map -> odom."""
        if self.prior is None:
            return None
        T = self.lookup("map", "odom", rclpy.time.Time())
        if T is None:
            return None
        R, t = tf_to_rt(T)
        G = self.grid
        jj, ii = np.mgrid[0:G.n, 0:G.n]
        x = G.ox + (ii + 0.5) * G.res
        y = G.oy + (jj + 0.5) * G.res
        mx = R[0, 0] * x + R[0, 1] * y + t[0]
        my = R[1, 0] * x + R[1, 1] * y + t[1]
        lines, res, origin = self.prior
        i = np.floor((mx - origin) / res).astype(np.int64)
        j = np.floor((my - origin) / res).astype(np.int64)
        n = lines.shape[0]
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        out = np.zeros((G.n, G.n), bool)
        out[ok] = lines[j[ok], i[ok]] > self.thr["walls"]
        return out

    # ------------------------------------------------------------------ output
    def publish(self, stamp):
        L = self.grid.layers
        walls = L["walls"] > self.thr["walls"]
        real = walls.copy()
        if self.virtual_on:
            virt = (time.monotonic() - L["virtual"]) < self.virtual_keep_s
            if virt.any():
                k = 2 * int(round(self.virtual_clear_m / self.res)) + 1
                near_real = cv2.dilate(walls.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
                walls = walls | (virt & ~near_real)
        prior = self.prior_walls(stamp)
        if prior is not None:
            walls |= prior & (L["walls"] > -1.0)        # saved lines, unless seen clearly free now
            real |= prior & (L["walls"] > -1.0)
        outside = self.outside_mask(real, L["seen"] > 0) if self.outside_on else None
        if outside is not None:
            walls = walls | outside                    # a wall to the planner too, never an "obstacle"
        obs = L["obstacles"] > self.thr["obstacles"]
        if self.obs_extra_px > 0 and obs.any():       # obstacles only: pass cones wider without narrowing the lane
            k = 2 * self.obs_extra_px + 1
            obs = cv2.dilate(obs.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        lethal = walls | obs
        dist = cv2.distanceTransform((~lethal).astype(np.uint8), cv2.DIST_L2, 5) * self.res
        cost = np.zeros(lethal.shape, np.int16)
        ramp = (dist > self.inscribed) & (dist < self.inscribed + self.decay_m)
        cost[ramp] = np.round(98 * (1 - (dist[ramp] - self.inscribed) / self.decay_m)).astype(np.int16)
        cost[L["offtrack"] > self.thr["offtrack"]] = np.maximum(cost[L["offtrack"] > self.thr["offtrack"]], self.offtrack_cost)
        cost[dist <= self.inscribed] = 99
        cost[lethal] = 100
        known = (L["seen"] > 0) | lethal
        cost[~known] = -1
        self.pub_cost.publish(self.grid_msg(cost, stamp))
        wl = np.where(walls, 100, np.where(known, 0, -1)).astype(np.int16)
        self.pub_walls.publish(self.grid_msg(wl, stamp))
        return cost

    def outside_mask(self, real, seen):
        """seen floor cells the car cannot reach without crossing a real line, or None (rule off this frame)."""
        G, L = self.grid, self.grid.layers
        if self.car_xy is None or G.ox is None:
            return None
        k = 2 * max(1, int(round(self.outside_gap_m / self.res))) + 1
        bar = cv2.dilate(real.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        i, j = int((self.car_xy[0] - G.ox) / self.res), int((self.car_xy[1] - G.oy) / self.res)
        if not (0 <= i < G.n and 0 <= j < G.n):
            return None
        # only floor the camera has seen connects (unseen cells let the fill walk round the line ends, behind the car:
        # the real drift replay marked 3 cells), plus 1 m round the car for the blind zone under the bumper
        jj, ii = np.ogrid[:G.n, :G.n]
        near = (ii - i) ** 2 + (jj - j) ** 2 <= (1.0 / self.res) ** 2
        _, lab = cv2.connectedComponents(((seen | near) & ~bar).astype(np.uint8), connectivity=4)
        seed = lab[j, i]
        if seed == 0:                                  # the car's cell is in a (widened) line: the side most around it
            rr = int(round(0.4 / self.res))
            win = lab[max(0, j - rr):j + rr + 1, max(0, i - rr):i + rr + 1]
            vals = win[win > 0]
            if vals.size == 0:
                self.stats["outside"] = "car on a line"
                return None
            seed = int(np.bincount(vals).argmax())
        inside = lab == seed
        dash = (time.monotonic() - L["dash"]) < self.outside_dash_keep_s
        ahead = (ii - i) * np.cos(self.car_xy[2]) + (jj - j) * np.sin(self.car_xy[2]) > 0.3 / self.res
        nd = int((inside & dash & ahead).sum())       # dashes AHEAD on the car's side: the way on is inside
        if nd < self.outside_min_dash:
            self.stats["outside"] = f"off: {nd} dash cells ahead on the car's side"
            return None
        out = seen & ~inside & ~bar
        self.stats["outside"] = int(out.sum())
        return out

    def update_view(self, small, line, track, cost, tw, Rw):
        h, w = small.shape[:2]
        cam = small.copy()
        if track is not None:
            tint = cam[track.reshape(h, w)].astype(np.int16)
            tint[:, 1] = np.minimum(255, tint[:, 1] + 60)
            cam[track.reshape(h, w)] = tint.astype(np.uint8)
        cam[line.reshape(h, w)] = (0, 0, 255)
        n = self.grid.n
        img = np.full((n, n, 3), 128, np.uint8)                    # unknown: mid gray
        img[cost >= 0] = np.stack([255 - 2 * cost[cost >= 0]] * 3, 1).clip(0, 255).astype(np.uint8)
        img[cost == 100] = (0, 0, 255)
        img = np.ascontiguousarray(img[::-1])                      # north up (OpenCV needs contiguous)
        ci = int((tw[0] - self.grid.ox) / self.res)
        cj = n - 1 - int((tw[1] - self.grid.oy) / self.res)
        hx = Rw[:, 0]
        cv2.circle(img, (ci, cj), 3, (255, 0, 0), -1)
        cv2.line(img, (ci, cj), (int(ci + 10 * hx[0]), int(cj - 10 * hx[1])), (255, 0, 0), 2)
        img = cv2.resize(img, (h, h), interpolation=cv2.INTER_NEAREST)
        out = np.hstack([cam, img])
        ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.view_cv:
            self.view["jpg"], self.view["seq"] = jpg.tobytes(), self.view["seq"] + 1
            self.view_cv.notify_all()

    def start_view(self):
        import http.server
        import threading
        self.view_cv = threading.Condition()
        node = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seq = -1
                with node.view_cv:
                    node.viewers += 1
                try:
                    while True:
                        with node.view_cv:
                            node.view_cv.wait_for(lambda: node.view["seq"] != seq, timeout=2.0)
                            seq, jpg = node.view["seq"], node.view["jpg"]
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode()
                                             + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with node.view_cv:
                        node.viewers -= 1

        srv = http.server.ThreadingHTTPServer(("0.0.0.0", self.view_port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.get_logger().info(f"costmap view on http://<car>:{self.view_port} (open in a browser)")

    def grid_msg(self, data, stamp):
        m = OccupancyGrid()
        m.header.stamp, m.header.frame_id = stamp, "odom"
        m.info.resolution = float(self.res)
        m.info.width = m.info.height = self.grid.n
        m.info.origin.position.x, m.info.origin.position.y = float(self.grid.ox), float(self.grid.oy)
        m.info.origin.orientation.w = 1.0
        m.data = array.array("b", data.astype(np.int8).tobytes())
        return m

    def status(self):
        L = self.grid.layers
        self.pub_status.publish(String(data=json.dumps({
            "frames": self.stats["frames"], "line_pixels": self.stats["line_px"],
            "wall_cells": int((L["walls"] > self.thr["walls"]).sum()),
            "obstacle_cells": int((L["obstacles"] > self.thr["obstacles"]).sum()),
            "offtrack_cells": int((L["offtrack"] > self.thr["offtrack"]).sum()),
            "line_map_cells": int((self.lines_map > self.thr["walls"]).sum()), "prior": self.prior is not None,
            "virtual_cells": int(self.stats.get("virtual", 0)),
            "outside": self.stats.get("outside", "rule off"),
            "dashes_kept_n": len(self.stats.get("dashes_kept", [])), "dashes_rejected_n": len(self.stats.get("dashes_rejected", [])),
            "single_dash_rejected": self.stats.pop("single_dash_rejected", 0),
            "dashes_kept": self.stats.pop("dashes_kept", [])[:20], "dashes_rejected": self.stats.pop("dashes_rejected", [])[:20]})))
        self.stats["frames"] = 0


def main():
    rclpy.init()
    node = CostmapNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
