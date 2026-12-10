"""
Obstacle detection + stereo depth on the OAK-D Pro W, and obstacle avoidance for donkeycar.

OakDProWObstacle  (camera part; CAMERA_TYPE = "OAKDPROW" with OBSTACLE_AVOID = True)
    The car's own OakDProW part (oak_prow.py: 160x100 RGB for the CNN/tub, aligned stereo depth,
    exposure cap, splat capture) with one addition: the obstacle model runs ON THE CAMERA
    (YOLO11n-seg: obstacle / person / racetrack, full 1280x800 view scaled to 416x256).
    On the car computer (light): decode the model output, take each object's distance from the
    stereo depth inside its mask.
    outputs: cam/image_array, cam/depth_array (as OakDProW), obstacles/dets: list of dicts with
             label, score, z_m (ahead, from the camera), x_lo_m/x_hi_m (left/right extent),
             box (pixels in 416x256), free_left/free_right (open track each side, px), on_track.

ObstacleAvoid  (after the pilot, before DriveMode)
    inputs:  user/mode, pilot/angle, pilot/throttle, obstacles/dets
    outputs: pilot/angle, pilot/throttle, obstacles/state
    Path clear: the CNN's steering/throttle pass through unchanged. Obstacle in the path: steers
    around, slows, stops; after a stop it reverses along the path it just drove and tries again.
    People: slows, stops, never steers around or backs up.

ManualAssist  (before DriveMode; OBSTACLE_ASSIST_MANUAL = True)
    In user (manual) mode only: slows and stops the car's forward throttle for obstacles/people in
    the path, so obstacle stopping can be tested with the gamepad before a CNN is trained. Never
    steers and never blocks reverse.

Units: x is to the car's right, z straight ahead, meters. donkeycar steering: -1 = left, +1 = right.
"""
import http.server
import json
import logging
import os
import threading
import time
from collections import deque

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CLASS_NAMES = ["obstacle", "person", "racetrack"]
NUM_CLASSES = len(CLASS_NAMES)
OBSTACLE, PERSON, TRACK = 0, 1, 2
NN_W, NN_H = 416, 256              # model input: full 1280x800 frame scaled (16:10 -> 416x256, ~1.5% squash)
COLORS = {OBSTACLE: (0, 165, 255), PERSON: (0, 0, 255), TRACK: (128, 128, 128)}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def decode_seg(out0, out1, conf_near, conf_far, near_row, iou=0.45):
    """YOLO11-seg output -> list of (class_id, score, (x1, y1, x2, y2), mask[NN_H, NN_W] uint8).
    out0: [1, 4+nc+32, N] boxes/classes/mask coefficients, out1: [1, 32, NN_H/4, NN_W/4] mask prototypes.
    Objects low in the frame (close to the car) are accepted at a lower confidence than far ones."""
    preds = out0[0].T
    protos = out1[0]
    boxes = preds[:, :4]
    cls_scores = preds[:, 4:4 + NUM_CLASSES]
    coeffs = preds[:, 4 + NUM_CLASSES:]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(cls)), cls]
    bottom = (boxes[:, 1] + boxes[:, 3] / 2) / NN_H
    keep = score > np.where(bottom > near_row, conf_near, conf_far)
    if not keep.any():
        return []
    boxes, score, cls, coeffs = boxes[keep], score[keep], cls[keep], coeffs[keep]
    xywh = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]], 1)
    # class-aware NMS: offset boxes per class so different classes never suppress each other
    off = (cls * 10000.0)[:, None]
    idx = cv2.dnn.NMSBoxes((xywh + np.hstack([off, off, 0 * off, 0 * off])).tolist(), score.tolist(), 0.0, iou)
    if len(idx) == 0:
        return []
    mh, mw = protos.shape[1:]
    pflat = protos.reshape(32, -1)
    out = []
    for i in np.array(idx).flatten():
        x, y, w, h = xywh[i]
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(NN_W, int(x + w)), min(NN_H, int(y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        m = cv2.resize(_sigmoid(coeffs[i] @ pflat).reshape(mh, mw), (NN_W, NN_H), interpolation=cv2.INTER_LINEAR)
        mask = np.zeros((NN_H, NN_W), np.uint8)
        mask[y1:y2, x1:x2] = m[y1:y2, x1:x2] > 0.5
        out.append((int(cls[i]), float(score[i]), (x1, y1, x2, y2), mask))
    return out


def measure(dets, depth_mm, fx, fy, cx, min_mm=60, max_mm=10000, near_pct=30):
    """Add 3D position to each obstacle/person from the depth inside its mask.
    Uses the 30th-percentile depth (the object's near face, not its middle).
    Objects at the bottom of the frame with no depth (closer than stereo can measure) are treated as very close."""
    track = np.zeros((NN_H, NN_W), np.uint8)
    for c, _, _, m in dets:
        if c == TRACK:
            track |= m
    have_track = track.any()
    track_near = cv2.dilate(track, np.ones((9, 9), np.uint8))   # "touching" = within a few pixels
    results = []
    for c, s, (x1, y1, x2, y2), m in dets:
        d = {"label": CLASS_NAMES[c], "class_id": c, "score": round(s, 3), "box": (x1, y1, x2, y2),
             "z_m": None, "x_lo_m": None, "x_hi_m": None, "x_m": None, "free_left": 0, "free_right": 0,
             "on_track": True, "mask": m}
        if c != TRACK:
            sel = (m == 1) & (depth_mm > min_mm) & (depth_mm < max_mm)
            if sel.sum() >= 15:
                z = float(np.percentile(depth_mm[sel], near_pct)) / 1000.0
            elif y2 > 0.85 * NN_H and (y2 - y1) > 0.3 * NN_H:
                z = 0.10   # fills the bottom of the frame but no stereo reading: too close to measure
            else:
                z = None
            if z is not None:
                ys, xs = np.nonzero(m)
                d["z_m"] = round(z, 3)
                d["x_lo_m"] = round((float(xs.min()) - cx) * z / fx, 3)
                d["x_hi_m"] = round((float(xs.max()) - cx) * z / fx, 3)
                d["x_m"] = round((float(np.median(xs)) - cx) * z / fx, 3)
            # open track on each side of the object, along the row where it touches the ground
            row = min(NN_H - 1, y2 - 1)
            cols = np.nonzero(track[row])[0]
            d["free_left"] = int((cols < x1).sum())
            d["free_right"] = int((cols > x2).sum())
            # does the object stand on / at the edge of the track? (bottom few rows of its mask)
            ys, xs = np.nonzero(m)
            if have_track and len(ys):
                foot = ys >= ys.max() - 3
                d["on_track"] = bool(track_near[np.minimum(ys[foot] + 2, NN_H - 1), xs[foot]].any())
        results.append(d)
    return results


class _Stream:
    """Debug view served by the car.
    http://<car-ip>:<port>/       MJPEG: masks, boxes, distances, depth, decision (only new frames are sent)
    http://<car-ip>:<port>/dets   JSON: the latest detections, distances from the bumper, decision, model fps
    Watch it in a window with obstacle_viewer.py, or in a browser."""
    def __init__(self, port):
        self.jpg, self.info, self.seq = None, b"{}", 0
        self.cond = threading.Condition()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/dets"):
                    with outer.cond:
                        body = outer.info
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with outer.cond:
                            outer.cond.wait_for(lambda: outer.seq != last, timeout=2.0)
                            j, last = outer.jpg, outer.seq
                        if j is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        logger.info(f"Obstacle view: http://<car-ip>:{port}  (window: python obstacle_viewer.py <car-ip>)")
        print(f"Obstacle view: http://<car-ip>:{port}  (window: python obstacle_viewer.py <car-ip>)")

    def publish(self, img, info=None):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                if info is not None:
                    self.info = json.dumps(info).encode()
                self.seq += 1
                self.cond.notify_all()


def draw(img, dets, depth_mm, state, path_half_w, fx, cx, cam_front=0.0):
    vis = img.copy()
    ov = vis.copy()
    for d in dets:
        ov[d["mask"] == 1] = COLORS[d["class_id"]]
    vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
    for d in dets:
        if d["class_id"] == TRACK:
            continue
        x1, y1, x2, y2 = d["box"]
        col = (0, 0, 255) if d.get("in_path") else COLORS[d["class_id"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        z = None if d["z_m"] is None else max(0.0, d["z_m"] - cam_front)       # from the bumper
        txt = f"{d['label']} {d['score']:.2f}" + (f" {z:.2f}m {z / 0.0254:.0f}in" if z is not None else " no depth")
        cv2.putText(vis, txt, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    # driving corridor at 1 m and 2 m ahead
    for z in (1.0, 2.0):
        u0, u1 = int(cx - path_half_w * fx / z), int(cx + path_half_w * fx / z)
        cv2.line(vis, (u0, NN_H - 1), (u0, NN_H - 30), (0, 255, 0), 1)
        cv2.line(vis, (u1, NN_H - 1), (u1, NN_H - 30), (0, 255, 0), 1)
    if state:
        col = (0, 200, 0) if state.startswith("clear") else (0, 0, 255)
        cv2.putText(vis, state, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
    dv = cv2.applyColorMap((255 - np.clip(depth_mm, 0, 4000) / 4000 * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dv[depth_mm == 0] = 0
    return np.hstack([vis, dv])


class _DebugSink:
    """Lets ObstacleAvoid show its decision on the camera's debug view."""
    camera = None


def make_obstacle_camera(base_cls):
    """OakDProW (from oak_prow.py) + the obstacle model on the camera."""
    import depthai as dai

    class OakDProWObstacle(base_cls):
        def __init__(self, blob, conf_near=0.25, conf_far=0.45, near_row=0.62,
                     stream_port=8890, cam_front=0.0, **kw):
            self.blob = blob
            self.cam_front = cam_front
            self.nn_fps, self._nn_last = 0.0, None
            self.conf_near, self.conf_far, self.near_row = conf_near, conf_far, near_row
            self.nn_q = self.nnimg_q = None
            self.full_depth = None
            self.dets = []
            self.state, self.path_boxes = "", []
            self.fx = self.fy = 1.0
            self.cx, self.cy = NN_W / 2, NN_H / 2
            super().__init__(**kw)          # builds the pipeline (see _build_pipeline) and opens the camera
            self.nn_q = self.device.getOutputQueue("nn", maxSize=1, blocking=False)
            self.nnimg_q = self.device.getOutputQueue("nnimg", maxSize=1, blocking=False)
            K = self.calibration.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 1280, 800)
            sx, sy = NN_W / 1280.0, NN_H / 800.0
            self.fx, self.fy, self.cx, self.cy = K[0][0] * sx, K[1][1] * sy, K[0][2] * sx, K[1][2] * sy
            self.stream = _Stream(stream_port) if stream_port else None
            _DebugSink.camera = self
            print(f"Obstacle model on the camera: {os.path.basename(blob)}")

        def _build_pipeline(self, fps, max_exposure_us, exposure_us, iso):
            p = super()._build_pipeline(fps, max_exposure_us, exposure_us, iso)
            cam = [n for n in p.getAllNodes() if isinstance(n, dai.node.ColorCamera)][0]
            cam.setPreviewSize(NN_W, NN_H)
            cam.setPreviewKeepAspectRatio(False)    # whole 1280x800 view, no side crop (as trained)
            cam.setInterleaved(False)
            cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
            nn = p.create(dai.node.NeuralNetwork)
            nn.setBlobPath(self.blob)
            nn.setNumInferenceThreads(2)
            nn.input.setBlocking(False)
            nn.input.setQueueSize(1)
            cam.preview.link(nn.input)
            for name, src in (("nn", nn.out), ("nnimg", nn.passthrough)):
                x = p.create(dai.node.XLinkOut)
                x.setStreamName(name)
                src.link(x.input)
            return p

        def _poll(self):
            super()._poll()                          # color + depth for the CNN/tub/splat, as before
            if self.nn_q is None:
                return
            n = self.nn_q.tryGet()
            if n is None:
                return
            layers = {k: np.array(n.getLayerFp16(k)) for k in n.getAllLayerNames()}
            psize = 32 * (NN_H // 4) * (NN_W // 4)
            out1 = [v for v in layers.values() if v.size == psize][0].reshape(1, 32, NN_H // 4, NN_W // 4)
            out0 = [v for v in layers.values() if v.size != psize][0].reshape(1, 4 + NUM_CLASSES + 32, -1)
            raw = decode_seg(out0, out1, self.conf_near, self.conf_far, self.near_row)
            fd = self.full_depth
            depth = (cv2.resize(fd, (NN_W, NN_H), interpolation=cv2.INTER_NEAREST) if fd is not None
                     else np.zeros((NN_H, NN_W), np.uint16))
            dets = measure(raw, depth, self.fx, self.fy, self.cx)
            now = time.time()
            if self._nn_last is not None:
                self.nn_fps = 0.9 * self.nn_fps + 0.1 / max(1e-3, now - self._nn_last)
            self._nn_last = now
            for d in dets:
                d["in_path"] = d["box"] in self.path_boxes
            self.dets = dets
            if self.stream is not None:
                img = self.nnimg_q.tryGet()
                if img is not None:
                    view = draw(img.getCvFrame(), dets, depth, self.state, 0.24, self.fx, self.cx, self.cam_front)
                    cv2.putText(view, f"model {self.nn_fps:.1f} fps", (NN_W - 120, NN_H - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                    info = {"t": now, "state": self.state, "model_fps": round(self.nn_fps, 1),
                            "dets": [{"label": d["label"], "score": round(float(d["score"]), 2),
                                      "bumper_m": None if d["z_m"] is None else round(max(0.0, d["z_m"] - self.cam_front), 3),
                                      "in_path": bool(d.get("in_path")), "on_track": bool(d.get("on_track")),
                                      "x_m": None if d.get("x_m") is None else round(float(d["x_m"]), 3)}
                                     for d in dets if d["class_id"] != TRACK]}
                    self.stream.publish(view, info)

        def run_threaded(self, recording=False):
            image, depth = super().run_threaded(recording)
            return image, depth, [{k: v for k, v in d.items() if k != "mask"} for d in self.dets]

        def run(self, recording=False):
            self._poll()
            return self.run_threaded(recording)

    return OakDProWObstacle


class ObstacleAvoid:
    """Adjusts the pilot's steering/throttle for obstacles in the car's path."""

    def __init__(self, cfg):
        g = lambda k, v: getattr(cfg, k, v)
        self.half_w = g("OBSTACLE_PATH_HALF_WIDTH_M", 0.24)   # half the car's width + margin: steer around inside this
        self.car_half = g("OBSTACLE_CAR_HALF_WIDTH_M", 0.14)  # half the car's actual width: only stop if it would hit
        self.cam_front = g("OBSTACLE_CAMERA_TO_FRONT_M", 0.127)  # camera to front bumper: distances are from the bumper
        self.look = g("OBSTACLE_LOOKAHEAD_M", 1.0)            # ignore anything farther than this
        self.slow_z = g("OBSTACLE_SLOW_M", 0.46)               # start slowing at this distance
        self.avoid_z = g("OBSTACLE_AVOID_M", 0.76)             # start steering around at this distance
        self.stop_z = g("OBSTACLE_STOP_M", 0.155)              # stop closer than this
        self.min_scale = g("OBSTACLE_MIN_THROTTLE_SCALE", 0.4)  # slowest fraction of pilot throttle while avoiding
        self.gain = g("OBSTACLE_STEER_GAIN", 1.0)             # most steering used to go around (1 = full lock)
        self.person_stop_z = g("OBSTACLE_PERSON_STOP_M", 0.305)
        self.person_slow_z = g("OBSTACLE_PERSON_SLOW_M", 0.61)
        self.resume_s = g("OBSTACLE_RESUME_S", 1.0)           # path must be clear this long before moving again
        self.hold_s = g("OBSTACLE_HOLD_S", 0.4)               # keep steering away briefly after losing sight
        self.smooth = g("OBSTACLE_SMOOTHING", 0.5)            # 0 = no smoothing, closer to 1 = smoother
        self.verbose = g("OBSTACLE_VERBOSE", True)
        self.max_curv = g("OBSTACLE_MAX_CURVATURE", 1.4)      # 1/m at full steering: tan(max steer angle) / wheelbase
        # back-up: after stopping at an obstacle, reverse until it is OBSTACLE_BACKUP_TO_M away, then try again
        self.backup = g("OBSTACLE_BACKUP", True)
        self.backup_to = g("OBSTACLE_BACKUP_TO_M", 0.46)       # reverse until the obstacle is this far (1.5 ft)
        self.backup_thr = -abs(g("OBSTACLE_BACKUP_THROTTLE", 0.4))  # reverse speed (same scale as pilot throttle)
        # Reversing is blind (the camera faces forward), so the car retraces the path it just drove:
        # it replays its own recent steering, newest first, with reverse throttle. The same steering in
        # reverse follows the same curve back, onto ground it has just driven over.
        self.history_s = g("OBSTACLE_BACKUP_HISTORY_S", 4.0)   # seconds of driving remembered for retracing
        self.history = deque()                                  # (seconds, angle, throttle) sent while driving forward
        self.last_t = None
        self.sent_angle = 0.0          # steering actually sent last loop
        self.backup_max_s = g("OBSTACLE_BACKUP_MAX_S", 3.0)    # never reverse longer than this
        self.backup_tries = g("OBSTACLE_BACKUP_TRIES", 3)      # give up (stay stopped) after this many tries
        self.pause_s = g("OBSTACLE_BACKUP_PAUSE_S", 0.4)       # stand still before/after reversing
        self.phase = "drive"           # drive | pause_in | reverse | pause_out
        self.phase_t = 0.0
        self.tries = 0
        self.retry_side = 0
        self.clear_long_since = None
        self.offset = 0.0
        self.scale = 1.0
        self.side = 0
        self.last_seen = 0.0
        self.stopped_since = None
        self.clear_since = None
        self.last_state = ""

    def hits_car(self, d, angle):
        """Would the car's body itself (no margin) run into it?"""
        z = d["z_m"]
        center = 0.5 * self.max_curv * angle * z * z
        return d["x_lo_m"] < center + self.car_half and d["x_hi_m"] > center - self.car_half

    def in_path(self, d, angle):
        """In the car's path: within the corridor the car will sweep, which bends with the pilot's steering
        (on a turn the car won't drive straight into what's outside the bend). Off-track objects only count
        when they are already very close."""
        if d["class_id"] not in (OBSTACLE, PERSON) or d.get("z_m") is None or d["z_m"] >= self.look:
            return False
        if not d.get("on_track", True) and d["z_m"] > self.stop_z + 0.2:
            return False
        z = d["z_m"]
        center = 0.5 * self.max_curv * angle * z * z        # lateral offset of the arc at distance z
        return d["x_lo_m"] < center + self.half_w and d["x_hi_m"] > center - self.half_w

    def run(self, mode, angle, throttle, dets):
        if angle is None or throttle is None or mode == "user":
            return angle, throttle, "manual"
        now = time.time()
        # distances from the front bumper, not the camera
        dets = [dict(d, z_m=max(0.0, d["z_m"] - self.cam_front)) if d.get("z_m") is not None else d for d in (dets or [])]
        # the car's path bends with the steering it is actually doing: the pilot's, or ours while going around
        path_angle = self.sent_angle if self.side else angle
        blockers = [d for d in dets if self.in_path(d, path_angle)]
        for d in dets:
            d["in_path"] = d in blockers
        near = min(blockers, key=lambda d: d["z_m"]) if blockers else None
        person_near = any(d["class_id"] == PERSON for d in blockers)

        # ---- back-up maneuver (obstacles only) ----
        if self.phase != "drive":
            out = self._backup_step(now, near, person_near)
            if out is not None:
                return self._finish(angle, throttle, *out, blockers)
        # forget past tries once the path has been clear for a while
        if near is None:
            self.clear_long_since = self.clear_long_since or now
            if now - self.clear_long_since > 2.0:
                self.tries, self.retry_side = 0, 0
        else:
            self.clear_long_since = None

        target_scale, target_offset, state = 1.0, 0.0, "clear"
        if near is not None:
            z, person = near["z_m"], near["class_id"] == PERSON
            stop_z = self.person_stop_z if person else self.stop_z
            slow_z = self.person_slow_z if person else self.slow_z
            if z <= stop_z and (person or self.hits_car(near, path_angle)):
                target_scale, state = 0.0, f"STOP {near['label']} {z:.2f}m"
            elif z <= stop_z:
                target_scale, state = self.min_scale, f"squeezing past {near['label']} {z:.2f}m"
            elif z < slow_z:
                target_scale = self.min_scale + (1 - self.min_scale) * (z - stop_z) / (slow_z - stop_z)
                state = f"slow {near['label']} {z:.2f}m"
            if not person and z < self.avoid_z:
                # steer to the side with more open track; if unknown, away from the object's center
                if near["free_left"] != near["free_right"]:
                    side = -1 if near["free_left"] > near["free_right"] else 1
                else:
                    side = -1 if near["x_m"] > 0 else 1
                if self.side and now - self.last_seen < self.hold_s:
                    side = self.side          # don't flip-flop between sides mid-maneuver
                if self.retry_side:
                    side = self.retry_side    # after backing up, go around the same side, harder
                # aim at a point beside the obstacle (its edge + half the car + margin, wider on each retry)
                # and steer the arc that reaches it (pure pursuit): firm early, easing off as the car clears it
                clearance = self.half_w * (1 + 0.3 * self.tries)
                aim_x = (near["x_lo_m"] - clearance) if side < 0 else (near["x_hi_m"] + clearance)
                curvature = 2 * aim_x / (aim_x * aim_x + z * z)
                aim_steer = float(np.clip(curvature / max(self.max_curv, 1e-3), -self.gain, self.gain))
                target_offset = aim_steer - angle          # replaces the pilot's steering while avoiding
                self.side, self.last_seen = side, now
                state += f" steer {'LEFT' if side < 0 else 'RIGHT'}"
        elif self.side and now - self.last_seen < self.hold_s:
            target_offset = self.offset       # briefly keep the avoid steering after the object leaves the path
            state = "passing"
        else:
            self.side = 0

        # stopped at an obstacle (not a person): back up and try again
        if (target_scale == 0.0 and near is not None and near["class_id"] == OBSTACLE and not person_near
                and self.backup and self.tries < self.backup_tries):
            self.phase, self.phase_t = "pause_in", now
            self.retry_side = self.side or (-1 if near.get("x_m", 0) > 0 else 1)
            self.offset, self.scale = 0.0, 0.0
            return self._finish(angle, throttle, 0.0, 0.0,
                                f"STOP {near['label']} {near['z_m']:.2f}m -> back up (try {self.tries + 1})", blockers)

        # stopped: wait until the path has been clear for resume_s
        if target_scale == 0.0:
            self.stopped_since = self.stopped_since or now
            self.clear_since = None
        elif self.stopped_since is not None:
            self.clear_since = self.clear_since or now
            if now - self.clear_since < self.resume_s:
                target_scale, state = 0.0, "waiting for clear path"
            else:
                self.stopped_since = self.clear_since = None

        a = self.smooth
        self.offset = a * self.offset + (1 - a) * target_offset
        self.scale = target_scale if target_scale == 0.0 else a * self.scale + (1 - a) * target_scale
        out_angle = float(np.clip(angle + self.offset, -1.0, 1.0))
        out_throttle = float(throttle * self.scale) if throttle > 0 else float(throttle)
        return self._finish(angle, throttle, out_angle, out_throttle, state, blockers)

    def _backup_step(self, now, near, person_near):
        """One loop step of the back-up maneuver. Returns (angle, throttle, state), or None when done."""
        t = now - self.phase_t
        if person_near:                                   # a person stepped into the path: just stop
            self.phase = "drive"
            self.stopped_since, self.clear_since = now, None
            return 0.0, 0.0, "STOP person (back-up cancelled)"
        if self.phase == "pause_in":                      # let the car settle before reversing
            if t < self.pause_s:
                return 0.0, 0.0, "back up: pause"
            self.phase, self.phase_t, self.seen_t = "reverse", now, now
            t = 0.0
            # retrace plan: newest step first; each step takes as long as needed to cover the same distance
            # at the reverse speed (distance ~ throttle x time)
            self.plan, total = [], 0.0
            for sec, ang, thr in reversed(self.history):
                total += sec * thr / abs(self.backup_thr)
                self.plan.append((total, ang))
        if self.phase == "reverse":
            # the obstacle we are backing away from: nearest obstacle ahead (in path or not)
            if near is not None:
                self.seen_t = now
            z = near["z_m"] if near is not None else None
            far_enough = z is not None and z >= self.backup_to
            lost = near is None and now - self.seen_t > 0.3 and t > 0.5
            step = next((ang for end, ang in self.plan if t < end), None)   # None: retraced all we remember
            if far_enough or lost or step is None or t > self.backup_max_s:
                self.phase, self.phase_t = "pause_out", now
                self.tries += 1
                # the retraced part of the path is no longer behind us
                self.history.clear()
                return 0.0, 0.0, "back up: done" + ("" if far_enough else " (end of known path)" if step is None else "")
            return step, self.backup_thr, f"back up (retrace) {z:.2f}m" if z is not None else "back up (retrace)"
        if self.phase == "pause_out":
            if t < self.pause_s:
                return 0.0, 0.0, "back up: pause"
            self.phase = "drive"
            self.offset, self.scale = 0.0, self.min_scale
            return None
        self.phase = "drive"
        return None

    def _finish(self, angle, throttle, out_angle, out_throttle, state, blockers):
        # remember what was actually sent while driving forward, so a back-up can retrace it
        now = time.time()
        if self.last_t is not None and self.phase == "drive" and out_throttle > 0:
            self.history.append((min(now - self.last_t, 0.2), out_angle, out_throttle))
            while sum(h[0] for h in self.history) > self.history_s:
                self.history.popleft()
        self.last_t = now
        self.sent_angle = out_angle
        if _DebugSink.camera is not None:
            _DebugSink.camera.state = state
            _DebugSink.camera.path_boxes = [d["box"] for d in blockers]
        if self.verbose and state.split(" ")[:2] != self.last_state.split(" ")[:2]:
            print(f"[obstacle] {state}  (pilot {angle:+.2f}/{throttle:.2f} -> {out_angle:+.2f}/{out_throttle:.2f})")
        self.last_state = state
        return out_angle, out_throttle, state


class ManualAssist:
    """Manual (user) mode only: slow/stop forward throttle for obstacles and people in the path.
    Same distances as ObstacleAvoid; never steers, never blocks reverse."""

    def __init__(self, cfg):
        self.avoid = ObstacleAvoid(cfg)

    def run(self, mode, angle, throttle, dets):
        if mode != "user" or angle is None or throttle is None or throttle <= 0:
            return angle, throttle
        a = self.avoid
        dets = [dict(d, z_m=max(0.0, d["z_m"] - a.cam_front)) if d.get("z_m") is not None else d for d in (dets or [])]
        blockers = [d for d in dets if a.in_path(d, angle)]
        if not blockers:
            return angle, throttle
        near = min(blockers, key=lambda d: d["z_m"])
        person = near["class_id"] == PERSON
        stop_z = a.person_stop_z if person else a.stop_z
        slow_z = a.person_slow_z if person else a.slow_z
        z = near["z_m"]
        if z <= stop_z and (person or a.hits_car(near, angle)):
            scale = 0.0
        elif z < slow_z:
            scale = a.min_scale + (1 - a.min_scale) * max(0.0, z - stop_z) / (slow_z - stop_z)
        else:
            scale = 1.0
        if _DebugSink.camera is not None:
            _DebugSink.camera.state = ("STOP" if scale == 0 else "slow" if scale < 1 else "clear") + f" (manual) {near['label']} {z:.2f}m"
            _DebugSink.camera.path_boxes = [d["box"] for d in blockers]
        return angle, throttle * scale
