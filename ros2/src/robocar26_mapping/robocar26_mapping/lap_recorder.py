"""
Lap recorder (feature 8): the data for a Gaussian splat of the track, built lap by lap.

While the car drives it keeps sharp keyframes (every 15 cm or 8° of motion) with their SLAM pose (map frame;
odom if SLAM is off). When the car comes back to where the lap started (after at least min_lap_m), the lap is
done and a training set for the PC is written, containing every keyframe so far:

  /data/splats/<run>/images/frame_00012.jpg     color, undistorted (the wide lens' calibration)
  /data/splats/<run>/depth/frame_00012.png      aligned depth, mm, 16 bit (same undistortion)
  /data/splats/<run>/lap_3/transforms.json      nerfstudio format: pinhole intrinsics, camera-to-world poses
  /data/splats/<run>/lap_3/sparse_pc.ply        colored points from the depth: the splat's starting points

On the PC: pc/train_laps.sh trains a splat (nerfstudio splatfacto) for each new lap folder (see pc/README.md).
It never runs in the control loop: it only reads camera frames and TF, and writes files.
Topics: /laps/status (JSON every 2 s), /laps/event (JSON when a lap is done).
"""
import json
import math
import os
import struct
import subprocess
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

def raw_stamp(data):
    """(sec, nanosec) from a serialized message starting with a Header, without decoding the image."""
    return struct.unpack_from("<iI" if data[1] == 1 else ">iI", data, 4)


GL = np.diag([1.0, -1.0, -1.0, 1.0])       # OpenCV camera axes (x right, y down, z ahead) -> nerfstudio/OpenGL


def quat_to_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\n"
                 "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(xyz)).encode())
        rec = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        f.write(rec.tobytes())


class LapRecorder(Node):
    def __init__(self):
        super().__init__("lap_recorder")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.root = P("output_dir", "/data/splats")
        self.kf_dist, self.kf_angle = P("keyframe_m", 0.15), math.radians(P("keyframe_deg", 8.0))
        self.min_lap, self.lap_radius = P("min_lap_m", 5.0), P("lap_radius_m", 1.5)
        self.sharp_ratio = P("sharpness_ratio", 0.5)       # keep frames at least this sharp vs. recent ones
        self.points_per_frame = P("points_per_frame", 1500)
        self.max_depth = P("max_depth_m", 4.0)
        self.pc_dest = P("pc_dest", "")                     # e.g. user@pc:/data/robocar26 (ssh key needed)
        self.run = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(self.root, self.run)     # made at the first keyframe (no empty runs)

        self.info = None
        self.maps = None
        self.depth = {}
        self.frames = []                 # dicts for transforms.json
        self.last_kf = None              # (x, y, yaw) of the camera at the last keyframe
        self.sharp = []
        self.lap = 0
        self.lap_start = None            # (x, y, yaw, travelled at start)
        self.travelled = 0.0
        self.prev_xy = None
        self.lap_t = time.monotonic()
        self.frame_world = None
        self.busy = False

        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(CameraInfo, "oak/rgb/camera_info", self.on_info, qos_profile_sensor_data)
        # images as raw bytes: decoded only for keyframes (the stamp is read from the bytes)
        self.create_subscription(Image, "oak/stereo/image_raw", self.on_depth, qos_profile_sensor_data, raw=True)
        self.create_subscription(Image, "oak/rgb/image_raw", self.on_color, qos_profile_sensor_data, raw=True)
        self.pub_status = self.create_publisher(String, "laps/status", 10)
        self.pub_event = self.create_publisher(String, "laps/event", 10)
        self.create_timer(2.0, self.status)
        self.get_logger().info(f"recording keyframes for splats in {self.dir}")

    def on_info(self, m):
        if self.info is not None:
            return
        self.info = m
        K = np.array(m.k).reshape(3, 3)
        D = np.array(m.d, float)
        w, h = m.width, m.height
        if D.size and np.abs(D).max() > 1e-9:
            newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0, (w, h))
            self.maps = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_32FC1)
            self.K = newK
        else:
            self.K = K
        self.cam_frame = m.header.frame_id

    def on_depth(self, b):
        self.depth[raw_stamp(b)] = b
        while len(self.depth) > 6:
            self.depth.pop(next(iter(self.depth)))

    def pose(self, frame, stamp):
        for world in ("map", "odom"):
            try:
                tr = self.tf.lookup_transform(world, frame, stamp, timeout=rclpy.duration.Duration(seconds=0.05)).transform
            except Exception:  # noqa: BLE001
                continue
            T = np.eye(4)
            T[:3, :3] = quat_to_mat(tr.rotation)
            T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            return world, T
        return None, None

    def on_color(self, b):
        if self.info is None or self.busy:
            return
        sec, nsec = raw_stamp(b)
        dm = self.depth.get((sec, nsec))
        if dm is None:
            return
        world, T = self.pose(self.cam_frame, rclpy.time.Time(seconds=sec, nanoseconds=nsec))
        if T is None:
            return
        if self.frame_world is None:
            self.frame_world = world
        elif world != self.frame_world:          # SLAM came or went mid-run: keep one frame per run
            return
        cx, cy = T[0, 3], T[1, 3]
        fwd = T[:3, 2]                            # optical z = viewing direction
        yaw = math.atan2(fwd[1], fwd[0])
        if self.prev_xy is not None:
            self.travelled += math.hypot(cx - self.prev_xy[0], cy - self.prev_xy[1])
        self.prev_xy = (cx, cy)
        self.check_lap(cx, cy, yaw)
        if self.last_kf is not None:
            d = math.hypot(cx - self.last_kf[0], cy - self.last_kf[1])
            da = abs(math.atan2(math.sin(yaw - self.last_kf[2]), math.cos(yaw - self.last_kf[2])))
            if d < self.kf_dist and da < self.kf_angle:
                return
        m = deserialize_message(b, Image)
        dm = deserialize_message(dm, Image)
        bgr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        ref = float(np.median(self.sharp)) if len(self.sharp) >= 5 else 0.0
        self.sharp = (self.sharp + [sharp])[-30:]
        if sharp < self.sharp_ratio * ref:        # motion blur: wait for a sharper frame
            return
        dep = np.frombuffer(dm.data, np.uint16).reshape(dm.height, dm.width)
        self.last_kf = (cx, cy, yaw)
        self.save_frame(bgr.copy(), dep.copy(), T)

    def save_frame(self, bgr, dep, T):
        if self.maps is not None:
            bgr = cv2.remap(bgr, self.maps[0], self.maps[1], cv2.INTER_LINEAR)
            dep = cv2.remap(dep, self.maps[0], self.maps[1], cv2.INTER_NEAREST)
        i = len(self.frames)
        if i == 0:
            os.makedirs(os.path.join(self.dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(self.dir, "depth"), exist_ok=True)
        name = f"frame_{i:05d}"
        cv2.imwrite(os.path.join(self.dir, "images", name + ".jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(self.dir, "depth", name + ".png"), dep)
        # a few colored 3D points from this frame, for the splat's starting point cloud
        K = self.K
        vs, us = np.nonzero((dep > 100) & (dep < self.max_depth * 1000))
        if len(us) > self.points_per_frame:
            pick = np.random.default_rng(i).choice(len(us), self.points_per_frame, replace=False)
            us, vs = us[pick], vs[pick]
        z = dep[vs, us] / 1000.0
        cam = np.stack([(us - K[0, 2]) * z / K[0, 0], (vs - K[1, 2]) * z / K[1, 1], z], 1)
        pts = cam @ T[:3, :3].T + T[:3, 3]
        self.frames.append({"file_path": f"../images/{name}.jpg", "depth_file_path": f"../depth/{name}.png",
                            "transform_matrix": (T @ GL).round(6).tolist(), "lap": self.lap,
                            "_pts": pts.astype(np.float32), "_rgb": bgr[vs, us][:, ::-1].copy()})

    def check_lap(self, x, y, yaw):
        if self.lap_start is None:
            if self.travelled > 0.05:
                self.lap_start = (x, y, yaw, self.travelled)
                self.lap_t = time.monotonic()
            return
        sx, sy, syaw, st = self.lap_start
        dy = abs(math.atan2(math.sin(yaw - syaw), math.cos(yaw - syaw)))
        # a lap = crossing the start line (through the start point, across the start heading) within lap_radius of
        # the start point, in either direction: lanes near the lines and SLAM drift of 1-2 m missed the old 0.6 m circle
        lon = (x - sx) * math.cos(syaw) + (y - sy) * math.sin(syaw)
        lat = -(x - sx) * math.sin(syaw) + (y - sy) * math.cos(syaw)
        prev, self.prev_lon = getattr(self, "prev_lon", None), lon
        crossed = prev is not None and ((dy < math.radians(60) and prev < 0.0 <= lon) or
                                        (dy > math.radians(120) and prev > 0.0 >= lon))
        if self.travelled - st >= self.min_lap and abs(lat) < self.lap_radius and crossed:
            self.lap += 1
            lap_s, lap_m = time.monotonic() - self.lap_t, self.travelled - st
            self.lap_start = (sx, sy, syaw, self.travelled)
            self.lap_t = time.monotonic()
            frames = list(self.frames)
            self.busy = True
            threading.Thread(target=self.write_lap, args=(self.lap, frames, lap_s, lap_m), daemon=True).start()

    def write_lap(self, lap, frames, lap_s, lap_m):
        try:
            out = os.path.join(self.dir, f"lap_{lap}")
            os.makedirs(out, exist_ok=True)
            K, w, h = self.K, self.info.width, self.info.height
            xyz = np.concatenate([f["_pts"] for f in frames]) if frames else np.zeros((0, 3), np.float32)
            rgb = np.concatenate([f["_rgb"] for f in frames]) if frames else np.zeros((0, 3), np.uint8)
            write_ply(os.path.join(out, "sparse_pc.ply"), xyz, rgb)
            meta = {"camera_model": "OPENCV", "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]),
                    "cy": float(K[1, 2]), "w": int(w), "h": int(h), "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
                    "depth_unit_scale_factor": 0.001, "ply_file_path": "sparse_pc.ply",
                    "frames": [{k: v for k, v in f.items() if not k.startswith("_")} for f in frames],
                    "robocar26": {"lap": lap, "lap_seconds": round(lap_s, 1), "lap_meters": round(lap_m, 2),
                                  "world_frame": self.frame_world, "keyframes": len(frames), "points": int(len(xyz))}}
            tmp = os.path.join(out, "transforms.json.tmp")
            json.dump(meta, open(tmp, "w"))
            os.replace(tmp, os.path.join(out, "transforms.json"))
            ev = {"lap": lap, "seconds": round(lap_s, 1), "meters": round(lap_m, 2), "keyframes": len(frames), "dir": out}
            self.pub_event.publish(String(data=json.dumps(ev)))
            self.get_logger().info(f"lap {lap} done: {lap_m:.1f} m in {lap_s:.1f} s, {len(frames)} keyframes -> {out}")
            if self.pc_dest:
                subprocess.Popen(["rsync", "-a", self.dir, self.pc_dest], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            self.give_back()
            self.busy = False

    def give_back(self):
        """The container runs as root: hand the run folder to the owner of output_dir (the jetson user on the T7),
        so it can be moved or deleted without sudo."""
        try:
            st = os.stat(self.root)
            if st.st_uid == os.getuid() or not os.path.isdir(self.dir):
                return
            for d, _, files in os.walk(self.dir):
                for p in [d] + [os.path.join(d, n) for n in files]:
                    os.chown(p, st.st_uid, st.st_gid)
        except OSError as e:
            self.get_logger().warn(f"could not hand {self.dir} to the T7 owner: {e}")

    def status(self):
        self.pub_status.publish(String(data=json.dumps({"run": self.run, "keyframes": len(self.frames), "laps": self.lap,
                                                        "travelled_m": round(self.travelled, 2), "world": self.frame_world})))


def main():
    rclpy.init()
    node = LapRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.give_back()                        # frames after the last lap too
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
