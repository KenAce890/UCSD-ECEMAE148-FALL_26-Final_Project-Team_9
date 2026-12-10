"""
Planner (feature 7): drives the car along the track, around obstacles, and backs up when stuck.

Every cycle (20 Hz), from the costmap (feature 6) and the EKF pose:
 1. Track corridor: a reference path is grown forward from the car in 10 cm steps (2.5 m). At each step the
    white lines (walls) left and right are looked up across the path; the path bends toward the middle between
    them (one line seen: half a track width from it; none: straight on). The track width is learned.
 2. Free space: across each step, the free stretch where the car's center may be (costmap < 99: walls and
    obstacles grown by half the car's width + margin). An obstacle on the path splits it: the planner takes
    the side with room, keeps that side until the obstacle is passed (no zig-zag). No free stretch = blocked.
 3. MPC (mpc.py, OSQP): steering for the next 2.5 m that stays inside the free stretches, prefers the track's
    middle (or the middle of the free side), and steers smoothly within the servo's speed. If the solver fails,
    pure pursuit on the same path is the fallback.
 4. Speed: max_speed, slower in curves (sideways acceleration limit), in narrow gaps, before a blocked spot,
    and while nothing of the track is seen yet. The drive gate still applies the obstacle node's speed limit.
 5. Backing up (your rule): stopped by an obstacle at the stop distance (6 in) -> reverse until it is 1.5 ft
    away, nose turning toward the free side, then plan again. A person: wait, don't back up.
    Backed up twice within 30 s and still blocked: wait until the way is clear (no back-and-forth).
On/off: /autonomy/enable (Bool; gamepad: hold RB, enable_hold_s; X = off); an e-stop turns it off. Off = it sends nothing.
Output: drive_auto (ackermann_mux input, lower priority than the gamepad) -> mux -> drive_gate -> VESC.
Also: /planner/path (Path), /planner/corridor (markers), /planner/state (JSON).
"""
import collections
import json
import math
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from .common import geometry, tf_to_xyyaw
from .corridor import Corridor, GridView
from .mpc import SpatialMPC


class Planner(Node):
    def __init__(self):
        super().__init__("planner")
        P = lambda n, v: self.declare_parameter(n, v).value
        g = geometry()
        self.L, self.bumper_x, self.half_w = g["wheelbase"], g["bumper_x"], g["width"] / 2
        self.max_steer = P("max_steer", g["max_steer"])
        self.v_max = P("max_speed", 0.8)
        self.v_explore = P("explore_speed", 0.4)           # nothing of the track seen ahead
        self.v_narrow = P("narrow_speed", 0.35)
        self.a_lat = P("max_lateral_accel", 1.5)            # m/s² in curves
        self.a_dec = P("decel", 1.0)
        self.n, self.ds = P("horizon_steps", 25), P("step_m", 0.1)
        self.scan_w = P("scan_half_width_m", 1.2)
        self.track_w = P("track_width_m", 1.13)             # first guess, learned from both lines
        self.center_gain = P("center_lookahead_m", 0.6)
        self.keep_middle = P("keep_from_edge_m", 0.08)
        self.steer_rate = P("steer_rate", 2.5)              # rad/s the servo turns
        self.rate = P("rate", 20.0)
        self.stop_m, self.slow_m = P("stop_m", 0.155), P("slow_m", 0.46)
        self.backup_speed = P("backup_speed", 0.25)
        self.backup_max_s = P("backup_max_s", 4.0)
        self.backup_steer = P("backup_steer", 0.25)
        # back-up steering checked against the track lines: of backup_steer, half, 0, and the other way, the first whose
        # reversing arc keeps the car's outline off the line cells (backup_steer alone took the car's edge 3-7 cm
        # over the line backing away from a barrier, Nano stadium sim 2026-12-09). false = always backup_steer.
        self.backup_line_check = P("backup_line_check", False)
        self.stuck_s = P("stuck_s", 0.8)
        self.stuck_backup_m = P("stuck_backup_m", 0.3)   # stuck at a line (no obstacle): back up this far by odometry
        self.backup_full = P("backup_full_distance", False)   # false: stop backing up as soon as the obstacle reads clear
        self.person_wait_m = P("person_wait_m", 1.0)      # a person this close near the path: stop and wait
        # keep waiting after a person was seen until the model has not seen one for this long AND depth shows nothing
        # where they were last seen (if that spot is in the planned path's way) and nothing within person_wait_m of the
        # bumper (for up to person_hold_max_s after the last sighting). The model's person flickers frame to frame:
        # between sightings the planner took them for an obstacle, backed up, went round and drove past them still
        # standing in the lane (Isaac 2026-12-09, person test). 0 = off (as before).
        self.person_hold_s = P("person_hold_s", 0.0)
        self.person_hold_max_s = P("person_hold_max_s", 60.0)
        self.person_xy = None                             # where the model last saw a person (odom x, y, radius)
        self.plan_xy = None                               # the last planned path (odom), for "is the person in its way"
        self.person_t = None
        self.enabled = P("enabled", False)
        # hold-to-drive: > 0 = on only while /autonomy/enable true keeps arriving (gamepad RB held, 20/s); off this
        # long after the last one (button let go, gamepad off or out of range) -> one stop command, then silence
        self.enable_hold_s = P("enable_hold_s", 0.2)
        self.enable_t = 0.0
        # the motor stalls below ~0.2 m/s: any moving command is at least this fast (0 = no floor)
        self.min_speed = P("min_speed", 0.3)
        self.costmap_timeout = P("costmap_timeout", 0.6)
        # no track line at all in the 2.5 m ahead for this long (off the track / lines lost in the dark; before, it
        # crept on at explore_speed, 10+ m off the courtyard track in the night sim): reverse slowly along the
        # car's own path (clear a few seconds ago) until the lines are seen again, then drive on. At most
        # retrace_max_m per try and 3 tries in 30 s, else stop and wait to be put back on the track.
        self.lost_stop_s = P("lines_lost_stop_s", 1.5)
        self.retrace_speed = P("retrace_speed", 0.3)
        self.retrace_max_m = P("retrace_max_m", 2.5)
        # reverse at least this far before "lines found again" counts (0 = drive on as soon as a line is seen)
        # reverse at least this far even if lines show up sooner (retrace_min.patch on the T7 uses 0.8; the sim found no
        # gain at the night U-turn, 2026-12-08). Same logic as that patch.
        self.retrace_min_m = P("retrace_min_m", 0.0)
        self.retrace_keep_trail = P("retrace_keep_trail", False)
        self.lines_lost_since = None
        self.trail = collections.deque(maxlen=120)     # own path (odom), every 5 cm while driving forward
        self.retrace = None
        self.retraces = []
        # where it drove off (the stretch driven with no lines in view, odom = EKF frame): never again. Stamped
        # into the costmap as blocked; if that leaves no way through, the usual "blocked: wait" applies.
        self.nogo_r = P("nogo_radius_m", 0.15)
        self.nogo_keep_s = P("nogo_keep_s", 900.0)
        self.nogo = []                                 # (x, y, t)

        self.mpc = SpatialMPC(n=self.n, ds=self.ds, u_max=math.tan(self.max_steer) / self.L, r_du=P("mpc_steer_smooth", 2.0))
        # one line in view: the corridor ends this far inside where the other line must be (track width away). < 0: off (as before)
        self.one_line_bound = P("one_line_bound_m", -1.0)
        self.corr = Corridor(self.n, self.ds, self.scan_w, self.track_w, self.center_gain, self.keep_middle, self.L, self.max_steer,
                             self.one_line_bound)
        self.cost = self.walls = None
        self.speed = 0.0
        self.nearest = {"bumper_m": 99.0, "label": "", "limit": 99.0}
        self.limit = 99.0
        self.u_prev = 0.0
        self.side = 0                 # +1 pass obstacles on the left, -1 right, 0 none chosen
        self.side_t = 0.0
        self.mode = "follow"
        self.mode_t = time.monotonic()
        self.stopped_since = None
        self.backup = None
        self.blocked_room = None
        self.backups = []
        self.state = {}

        self.tf = Buffer()
        TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "costmap/local", lambda m: setattr(self, "cost", self.with_nogo(GridView(m))), latched)
        self.create_subscription(OccupancyGrid, "costmap/walls", lambda m: setattr(self, "walls", GridView(m)), latched)
        self.create_subscription(Odometry, "odometry/filtered", lambda m: setattr(self, "speed", m.twist.twist.linear.x), 10)
        self.create_subscription(String, "obstacles/nearest", lambda m: setattr(self, "nearest", json.loads(m.data)), 10)
        self.create_subscription(Float32, "speed_limit", lambda m: setattr(self, "limit", m.data), 10)
        self.create_subscription(Bool, "autonomy/enable", self.on_enable, 10)
        self.create_subscription(Detection3DArray, "obstacles/detections", self.on_detections, 10)
        self.create_subscription(Bool, "estop", lambda m: m.data and self.on_enable(Bool(data=False)), 10)
        self.pub = self.create_publisher(AckermannDriveStamped, "drive_auto", 10)
        self.pub_path = self.create_publisher(Path, "planner/path", 10)
        self.pub_mark = self.create_publisher(MarkerArray, "planner/corridor", 10)
        self.pub_state = self.create_publisher(String, "planner/state", 10)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f"planner {'ON' if self.enabled else 'off (gamepad: hold RB, or keep publishing true on /autonomy/enable)'}; "
                               f"max {self.v_max} m/s")

    def on_enable(self, m):
        if m.data:
            self.enable_t = time.monotonic()
        if m.data != self.enabled:       # only on a change: held, this arrives 20 times a second
            self.get_logger().info("autonomy ON" if m.data else "autonomy off")
            self.enabled = m.data
            self.mode, self.backup = "follow", None
            if not m.data:
                self.send(0.0, 0.0, "autonomy off")

    # ------------------------------------------------------------------ main loop
    def tick(self):
        if not self.enabled:
            return
        now = time.monotonic()
        if self.enable_hold_s > 0 and now - self.enable_t > self.enable_hold_s:
            self.enabled = False
            self.mode, self.backup = "follow", None
            self.get_logger().info("autonomy off (hold button let go)")
            return self.send(0.0, 0.0, "hold button let go: stopped")
        try:
            tr = self.tf.lookup_transform("odom", "base_link", rclpy.time.Time()).transform
        except Exception:  # noqa: BLE001
            return self.send(0.0, 0.0, "waiting for the pose (EKF)")
        if self.cost is None or self.walls is None:
            return self.send(0.0, 0.0, "waiting for the costmap")
        age = self.get_clock().now().nanoseconds * 1e-9 - (self.cost.stamp.sec + self.cost.stamp.nanosec * 1e-9)
        if age > self.costmap_timeout:
            return self.send(0.0, 0.0, f"costmap {age:.1f} s old: stopped")
        x0, y0, yaw0 = tf_to_xyyaw(tr)

        near = self.nearest
        pm = near.get("person_m", 99.0)
        held = False
        if self.person_hold_s > 0:
            if pm < self.person_wait_m:
                self.person_t = now
            elif self.person_t is not None:
                since = now - self.person_t
                # depth: something still standing where the model last saw them (costmap obstacle cells), also a bit
                # beside the path (outside the obstacle node's path check: the planner went round a person standing
                # there), but only while that spot is in the planned path's way: a person standing beside the track
                # (seen again from the U-turn) is no reason to keep waiting (Isaac 2026-12-09)
                there = (self.person_xy is not None and self.in_plan_way(self.person_xy)
                         and self.obstacle_near(self.person_xy))
                held = since < self.person_hold_s or ((near["bumper_m"] < self.person_wait_m or there) and since < self.person_hold_max_s)
                if not held:
                    self.person_t = self.person_xy = None
        if held:                                      # a person was just here: still waiting (no backing up, no going round)
            self.stopped_since = None
            if self.mode == "backup":
                self.mode, self.mode_t = "pause", now
            return self.send(0.0, 0.0, f"person seen {now - self.person_t:.1f} s ago, something still ahead: waiting"
                             if now - self.person_t >= self.person_hold_s else f"person seen {now - self.person_t:.1f} s ago: waiting")
        if pm < self.person_wait_m:                   # your rule: a person -> wait (never back up or squeeze past)
            self.stopped_since = None
            if self.mode == "backup":
                self.mode, self.mode_t = "pause", now
            return self.send(0.0, 0.0, f"person {pm:.2f} m ahead: waiting")

        # backing up (obstacle at the stop distance and the car has stopped)
        if self.mode == "backup":
            b = self.backup
            gone = math.hypot(x0 - b["x"], y0 - b["y"])
            # not "until the obstacle reads far enough": the obstacle node checks the path for the CURRENT steering,
            # and backing up flips it, so the thing in front drops out of the checked path at once and reads clear
            # without the car having moved ("backed up 0.00 m", then stuck again: real car 2026-12-08 runs 050230 and
            # 054103, and the sim at the planter). dist was computed to reach slow_m; it is driven in full.
            clear = (not self.backup_full) and near["bumper_m"] >= self.slow_m     # the old rule (backup_full_distance: false)
            if gone >= b["dist"] or clear or now - b["t"] > self.backup_max_s:
                self.mode, self.mode_t = "pause", now
                return self.send(0.0, 0.0, f"backed up {gone:.2f} m")
            return self.send(-self.backup_speed, b["steer"], f"backing up {gone:.2f}/{b['dist']:.2f} m")
        if self.mode == "pause":
            if now - self.mode_t < 0.7:
                return self.send(0.0, 0.0, "replanning")
            self.backups = [t for t in self.backups if now - t < 30.0]
            self.mode = "wait" if len(self.backups) >= 2 else "follow"
        if self.mode in ("retrace", "lost"):
            walls_now = self.corr.build(self.walls, self.cost, x0, y0, yaw0)[-1]
            r = self.retrace
            short = (self.mode == "retrace" and r is not None and r["pts"]
                     and r["gone"] + math.hypot(x0 - r["px"], y0 - r["py"]) < self.retrace_min_m)
            if walls_now >= 2 and not short:           # lines in view again (and backed up far enough): drive on
                # keep the path not reversed over yet (older history): if the lines are lost again right away, the
                # next retrace can go back past where this one stopped. Cleared, the second try only had the ~0.4 m
                # driven since and gave up ("no track lines after reversing 0.4 m": the real car's "backs up only
                # ~0.5 m, full lock into the same spot", sim 2026-12-08)
                keep = collections.deque(maxlen=120)
                if self.retrace_keep_trail:
                    keep.extend((qx, qy, False) for qx, qy in reversed(self.retrace["pts"]))
                self.mode, self.lines_lost_since, self.trail = "follow", None, keep
                return self.send(0.0, 0.0, "track lines found again: driving on")
            if self.mode == "lost":
                return self.send(0.0, 0.0, "no track lines: stopped (put the car back on the track)")
            r = self.retrace
            r["gone"] += math.hypot(x0 - r["px"], y0 - r["py"])
            r["px"], r["py"] = x0, y0
            pts = r["pts"]
            while pts and math.hypot(pts[0][0] - x0, pts[0][1] - y0) < 0.15:
                pts.pop(0)
            if not pts and walls_now >= 2:             # own path used up before retrace_min_m, lines in view: drive on
                self.mode, self.lines_lost_since, self.trail = "follow", None, collections.deque(maxlen=120)
                return self.send(0.0, 0.0, "track lines found again: driving on")
            if not pts or r["gone"] > self.retrace_max_m:
                self.mode = "lost"
                return self.send(0.0, 0.0, f"no track lines after reversing {r['gone']:.1f} m: stopped")
            tx, ty = next(((qx, qy) for qx, qy in pts if math.hypot(qx - x0, qy - y0) >= 0.4), pts[-1])
            tx, ty = tx - x0, ty - y0
            ly = -math.sin(yaw0) * tx + math.cos(yaw0) * ty  # target sideways in the car frame (it's behind)
            steer = float(np.clip(math.atan(2 * self.L * ly / max(0.09, tx * tx + ty * ty)), -self.max_steer, self.max_steer))
            return self.send(-self.retrace_speed, steer, f"track lines lost: reversing along own path {r['gone']:.1f} m")
        if self.mode == "wait":                       # backed up twice and still blocked: wait for the way to clear
            *_, blocked_at, _ = self.corr.build(self.walls, self.cost, x0, y0, yaw0)
            if blocked_at is None and near["bumper_m"] > self.slow_m:
                self.mode, self.backups = "follow", []
            else:
                return self.send(0.0, 0.0, "blocked: waiting for the way to clear")
        at_obstacle = near["bumper_m"] <= self.stop_m + 0.05
        at_block = self.blocked_room is not None and self.blocked_room < 0.3
        stopped = abs(self.speed) < 0.03 and (at_obstacle or at_block)
        self.stopped_since = (self.stopped_since or now) if stopped else None
        if self.stopped_since and now - self.stopped_since > self.stuck_s:
            if near["label"] == "person":
                return self.send(0.0, 0.0, "person in the way: waiting")
            dist = max(0.1, self.slow_m - near["bumper_m"]) if at_obstacle else self.stuck_backup_m
            self.mode = "backup"
            self.backups.append(now)
            self.backup = {"x": x0, "y": y0, "t": now, "dist": dist, "side": self.corr.side or 1}
            self.backup["steer"] = -self.backup["side"] * self.backup_steer
            if self.backup_line_check:
                self.backup["steer"] = self.backup_steer_clear(x0, y0, yaw0, dist + 0.1, self.backup["steer"])
            self.stopped_since = None
            return self.send(0.0, 0.0, f"stuck ({near['label'] or 'blocked'} {near['bumper_m']:.2f} m): backing up {dist:.2f} m")

        px, py, ph, kappa, lb, ub, yref, blocked_at, walls_seen = self.corr.build(self.walls, self.cost, x0, y0, yaw0)
        if not self.trail or math.hypot(x0 - self.trail[-1][0], y0 - self.trail[-1][1]) > 0.05:
            self.trail.append((x0, y0, walls_seen == 0))
        if walls_seen == 0:
            self.lines_lost_since = self.lines_lost_since or now
            if now - self.lines_lost_since > self.lost_stop_s:
                self.retraces = [t for t in self.retraces if now - t < 30.0]
                if len(self.retraces) >= 3 or len(self.trail) < 3:
                    self.mode = "lost"
                    return self.send(0.0, 0.0, "no track lines (lost 3 times in 30 s): stopped")
                self.retraces.append(now)
                self.mode = "retrace"
                self.retrace = {"pts": [(q[0], q[1]) for q in reversed(self.trail)], "gone": 0.0, "px": x0, "py": y0}
                off = [(q[0], q[1], now) for q in self.trail if q[2]]          # driven with no lines in view
                self.nogo = (self.nogo + off)[-300:]
                self.trail = collections.deque(maxlen=120)
                return self.send(0.0, 0.0, f"no track lines ahead for {now - self.lines_lost_since:.1f} s: reversing")
        else:
            self.lines_lost_since = None
        v_now = max(0.2, abs(self.speed))
        du_max = self.steer_rate * self.ds / (v_now * self.L)
        u, ey, ok = self.mpc.solve(0.0, 0.0, kappa, yref, lb, ub, self.u_prev, du_max)
        how = "mpc"
        if not ok:                                     # pure pursuit on the same path
            how = "pure pursuit"
            Ld = float(np.clip(0.5 + 0.5 * v_now, 0.5, 1.2))
            k = min(self.n, int(Ld / self.ds))
            tx = px[k] - math.sin(ph[k]) * yref[k] - x0
            ty = py[k] + math.cos(ph[k]) * yref[k] - y0
            ly = -math.sin(yaw0) * tx + math.cos(yaw0) * ty
            u = np.full(self.n, 2 * ly / max(Ld, 0.3) ** 2)
            ey = yref.copy()
        u0 = float(np.clip(0.5 * (u[0] + u[1]), -self.mpc.u_max, self.mpc.u_max))
        self.u_prev = u0
        steer = math.atan(self.L * u0)

        v = self.v_max
        reach = max(1, int(1.2 / self.ds))
        v = min(v, math.sqrt(self.a_lat / max(1e-3, float(np.abs(u[:reach]).max()))))
        width = (ub - lb)[3:reach + 3]
        if width.size and width.min() < 0.12:
            v = min(v, self.v_narrow)
        if walls_seen < 3:
            v = min(v, self.v_explore)
        why = how
        self.blocked_room = None
        if blocked_at is not None:
            room = blocked_at - self.bumper_x
            self.blocked_room = room
            if near["bumper_m"] < 1.5 and near["bumper_m"] <= room + 0.3:
                # the block IS the obstacle the obstacle node sees: creep on, its 6 in stop (via the gate) ends the
                # approach. A line blocking nearer than that obstacle is a line: stop before it (real car 2026-12-09:
                # a planter 1 m off made it creep at 0.3 m/s with the line 0.1 m ahead, then over it)
                v = min(v, max(0.15, math.sqrt(2 * self.a_dec * max(0.0, room - 0.1))))
            else:                                   # blocked by lines only: stop before, never creep over a line
                v = min(v, math.sqrt(2 * self.a_dec * max(0.0, room - 0.15)))
            why += f", blocked {room:.2f} m ahead"
        self.publish_path(px, py, ph, ey, lb, ub)
        self.send(v, steer, why, extra={"side": self.corr.side, "track_w": round(self.corr.track_w, 2), "walls_seen": walls_seen})

    def with_nogo(self, g):
        """the costmap with the places it drove off the track marked blocked."""
        now = time.monotonic()
        self.nogo = [q for q in self.nogo if now - q[2] < self.nogo_keep_s]
        if not self.nogo:
            return g
        g.data = g.data.copy()
        xs = g.ox + (np.arange(g.w) + 0.5) * g.res
        ys = g.oy + (np.arange(g.h) + 0.5) * g.res
        for qx, qy, _ in self.nogo:
            i0, i1 = np.searchsorted(xs, [qx - self.nogo_r, qx + self.nogo_r])
            j0, j1 = np.searchsorted(ys, [qy - self.nogo_r, qy + self.nogo_r])
            if i0 >= i1 or j0 >= j1:
                continue
            d2 = (xs[None, i0:i1] - qx) ** 2 + (ys[j0:j1, None] - qy) ** 2
            g.data[j0:j1, i0:i1][d2 <= self.nogo_r ** 2] = 100
        return g

    def on_detections(self, m):
        """remember where the model saw a person (odom), for person_hold_s."""
        if self.person_hold_s <= 0:
            return
        ps = [d for d in m.detections if d.results and d.results[0].hypothesis.class_id == "person"]
        if not ps:
            return
        try:
            tr = self.tf.lookup_transform("odom", "base_link", rclpy.time.Time()).transform
        except Exception:  # noqa: BLE001
            return
        x0, y0, yaw0 = tf_to_xyyaw(tr)
        d = min(ps, key=lambda d: d.bbox.center.position.x)
        bx, by = d.bbox.center.position.x, d.bbox.center.position.y
        c, s_ = math.cos(yaw0), math.sin(yaw0)
        self.person_xy = (x0 + c * bx - s_ * by, y0 + s_ * bx + c * by, max(0.35, d.bbox.size.y / 2 + 0.15))

    def backup_steer_clear(self, x0, y0, yaw0, dist, pref):
        """steering for backing up dist m: pref, pref/2, 0, -pref/2, -pref, the first whose arc keeps the car's outline
        (corners and side midpoints) off line cells; else the one touching the fewest."""
        if self.walls is None:
            return pref
        ox = np.array([-0.07, -0.07, self.bumper_x, self.bumper_x, 0.17, 0.17])
        oy = np.array([-self.half_w, self.half_w, -self.half_w, self.half_w, -self.half_w, self.half_w])
        best, best_n = pref, None
        for st in (pref, pref / 2, 0.0, -pref / 2, -pref):
            x, y, yaw, n = x0, y0, yaw0, 0
            for _ in range(int(dist / 0.05) + 1):
                x, y = x - 0.05 * math.cos(yaw), y - 0.05 * math.sin(yaw)
                yaw -= 0.05 / self.L * math.tan(st)
                c, s_ = math.cos(yaw), math.sin(yaw)
                n += int((self.walls.sample(x + c * ox - s_ * oy, y + s_ * ox + c * oy) >= 100).sum())
            if n == 0:
                return st
            if best_n is None or n < best_n:
                best, best_n = st, n
        return best

    def in_plan_way(self, p):
        """p = (x, y, r) in odom within the car's half width + 0.1 m of the planned path's first 2 m."""
        if self.plan_xy is None or len(self.plan_xy) == 0:
            return True                                   # no plan to compare with: assume in the way
        xy = self.plan_xy
        seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        xy = xy[seg <= 2.0]
        return bool(np.min(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1])) < p[2] + self.half_w + 0.1)

    def obstacle_near(self, p):
        """costmap obstacle cells (depth points; not track lines) within p's radius of p = (x, y, r) in odom."""
        if self.cost is None:
            return False
        x, y, r = p
        g = np.arange(-r, r + 1e-6, self.cost.res)
        xs, ys = np.meshgrid(g, g)
        k = xs ** 2 + ys ** 2 <= r * r
        xs, ys = xs[k] + x, ys[k] + y
        v = self.cost.sample(xs, ys)
        wl = self.walls.sample(xs, ys) if self.walls is not None else np.zeros_like(v)
        return bool(((v >= 100) & (wl < 100)).sum() >= 3)

    def send(self, speed, steer, why, extra=None):
        m = AckermannDriveStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "base_link"
        if self.min_speed > 0 and 0.0 < abs(speed) < self.min_speed:   # slower than the motor can turn: it stalls
            speed = math.copysign(self.min_speed, speed) if abs(speed) >= 0.5 * self.min_speed else 0.0
        m.drive.speed, m.drive.steering_angle = float(speed), float(steer)
        self.pub.publish(m)
        st = {"mode": self.mode, "speed": round(speed, 2), "steer": round(steer, 3), "why": why, **(extra or {})}
        if st != self.state:
            self.state = st
            self.pub_state.publish(String(data=json.dumps(st)))

    def publish_path(self, px, py, ph, ey, lb, ub):
        nx, ny = -np.sin(ph), np.cos(ph)
        path = Path()
        path.header.stamp, path.header.frame_id = self.get_clock().now().to_msg(), "odom"
        for k in range(len(px)):
            p = PoseStamped()
            p.header = path.header
            p.pose.position.x, p.pose.position.y = float(px[k] + ey[k] * nx[k]), float(py[k] + ey[k] * ny[k])
            p.pose.orientation.z, p.pose.orientation.w = math.sin(ph[k] / 2), math.cos(ph[k] / 2)
            path.poses.append(p)
        self.pub_path.publish(path)
        self.plan_xy = np.array([[p.pose.position.x, p.pose.position.y] for p in path.poses]) if path.poses else None
        ma = MarkerArray()
        for i, (bound, col) in enumerate(((lb, (0.2, 0.6, 1.0)), (ub, (1.0, 0.6, 0.2)))):
            mk = Marker(header=path.header, ns="corridor", id=i, type=Marker.LINE_STRIP, action=Marker.ADD)
            mk.scale.x, mk.pose.orientation.w = 0.02, 1.0
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = (*col, 0.9)
            mk.points = [Point(x=float(px[k] + bound[k] * nx[k]), y=float(py[k] + bound[k] * ny[k])) for k in range(3, len(px))]
            ma.markers.append(mk)
        self.pub_mark.publish(ma)


def main():
    rclpy.init()
    node = Planner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
