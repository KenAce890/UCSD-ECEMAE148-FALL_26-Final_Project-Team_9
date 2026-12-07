"""
OAK-D Pro W camera node: one camera pipeline for everything, with the obstacle model running ON THE CAMERA.

Publishes (same names as depthai_ros_driver, so the EKF, recorder and tests don't change):
  /oak/rgb/image_raw        bgr8 640x400 (1280x800 sensor scaled 1/2 on the camera; hires: 1280x800)
  /oak/rgb/image_mono       mono8, the same frame in gray (for cuVSLAM; only while subscribed)
  /oak/rgb/camera_info
  /oak/stereo/image_raw     16UC1 depth in mm, aligned pixel-for-pixel to the color image
  /oak/stereo/camera_info
  /oak/imu/data             gyro + accel (BNO086), frame oak_imu_frame
  /oak/nn/detections        vision_msgs/Detection2DArray: obstacle / person / racetrack, boxes in color-image pixels,
                            id = the object's number in /oak/nn/instances
  /oak/nn/instances         mono8 416x256: pixel = object number (0 = nothing); stamped like the color frame it saw
  /oak/nn/classes           mono8 416x256: pixel = 1 track, 2 obstacle, 3 person (0 = nothing); only with a subscriber
  /oak/status               String (JSON) once a second: USB speed, fps of each stream, chip temperature

Parameters: usb2 (15 fps, color sent as MJPEG), hires (1280x800 color + depth), fps, ir_dots (0..1),
max_exposure_us (auto-exposure cap so frames stay sharp while moving), blob, conf_near, conf_far, near_row.
"""
import json
import math
import sys
import threading
import time
from collections import deque

sys.path.insert(0, "/opt/depthai2")    # depthai 2.34 (docker/Dockerfile); the image's own depthai is 3.x
import cv2  # noqa: E402
import depthai as dai  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_ros import StaticTransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

from .yolo_seg import CLASS_NAMES, NN_H, NN_W, OBSTACLE, PERSON, TRACK, decode_seg, split_layers  # noqa: E402

CLASS_VALUE = {TRACK: 1, OBSTACLE: 2, PERSON: 3}   # /oak/nn/classes pixel values (0 = nothing), as tests/simworld.py

RGB_FRAME = "oak_rgb_camera_optical_frame"
IMU_FRAME = "oak_imu_frame"


class OakNode(Node):
    def __init__(self):
        super().__init__("oak")
        P = lambda n, v: self.declare_parameter(n, v).value
        self.usb2 = P("usb2", False)
        self.hires = P("hires", False)
        self.fps = float(P("fps", 15.0 if self.usb2 else 30.0))
        self.ir_dots = float(P("ir_dots", 0.5))
        # IMU axes in the color camera's optical frame (3x3, row-major, imu -> camera), from tests/imu_axes.py;
        # used when the OAK has no IMU calibration stored (this one doesn't). All zeros = not measured.
        self.imu_to_camera = [float(x) for x in P("imu_to_camera", [0.0] * 9)]
        self.max_exp = int(P("max_exposure_us", 4000))
        self.blob = P("blob", "/data/models/robocar26_yolo11n_seg_256x416.blob")
        self.use_nn = P("nn", True)
        self.conf_near, self.conf_far, self.near_row = P("conf_near", 0.25), P("conf_far", 0.45), P("near_row", 0.62)
        self.W, self.H = (1280, 800) if self.hires else (640, 400)

        self.pub_rgb = self.create_publisher(Image, "oak/rgb/image_raw", qos_profile_sensor_data)
        self.pub_rgb_info = self.create_publisher(CameraInfo, "oak/rgb/camera_info", qos_profile_sensor_data)
        # gray copy of the color frame for cuVSLAM (made only while someone listens)
        self.pub_mono = self.create_publisher(Image, "oak/rgb/image_mono", qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(Image, "oak/stereo/image_raw", qos_profile_sensor_data)
        self.pub_depth_info = self.create_publisher(CameraInfo, "oak/stereo/camera_info", qos_profile_sensor_data)
        self.pub_imu = self.create_publisher(Imu, "oak/imu/data", qos_profile_sensor_data)
        self.pub_det = self.create_publisher(Detection2DArray, "oak/nn/detections", 10)
        self.pub_inst = self.create_publisher(Image, "oak/nn/instances", 10)
        self.pub_cls = self.create_publisher(Image, "oak/nn/classes", qos_profile_sensor_data)   # VIGS-Fusion masks
        self.pub_status = self.create_publisher(String, "oak/status", 10)

        self.counts = {"rgb": 0, "depth": 0, "nn": 0, "imu": 0}
        self.device = self.open()
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        self.last_counts, self.last_t = dict(self.counts), time.monotonic()
        self.create_timer(1.0, self.status)

    # ------------------------------------------------------------------ camera
    def pipeline(self):
        p = dai.Pipeline()
        cam = p.create(dai.node.ColorCamera)
        cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_800_P)
        cam.setFps(self.fps)
        if not self.hires:
            cam.setIspScale(1, 2)
        cam.initialControl.setAutoExposureEnable()
        cam.initialControl.setAutoExposureLimit(self.max_exp)

        def out(name, src):
            x = p.create(dai.node.XLinkOut)
            x.setStreamName(name)
            src.link(x.input)

        if self.usb2:                       # MJPEG over USB 2
            cam.setVideoSize(self.W, self.H)
            enc = p.create(dai.node.VideoEncoder)
            enc.setDefaultProfilePreset(self.fps, dai.VideoEncoderProperties.Profile.MJPEG)
            enc.setQuality(85)
            cam.video.link(enc.input)
            out("rgb", enc.bitstream)
        else:
            out("rgb", cam.isp)

        left, right = p.create(dai.node.MonoCamera), p.create(dai.node.MonoCamera)
        for mono, socket in ((left, dai.CameraBoardSocket.CAM_B), (right, dai.CameraBoardSocket.CAM_C)):
            mono.setBoardSocket(socket)
            mono.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
            mono.setFps(self.fps)
        stereo = p.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(self.W, self.H)
        left.out.link(stereo.left)
        right.out.link(stereo.right)
        out("depth", stereo.depth)

        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], 400)
        imu.setBatchReportThreshold(4)
        imu.setMaxBatchReports(20)
        out("imu", imu.out)

        if self.use_nn:
            cam.setPreviewSize(NN_W, NN_H)
            cam.setPreviewKeepAspectRatio(False)        # whole view, as the model was trained
            cam.setInterleaved(False)
            cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
            nn = p.create(dai.node.NeuralNetwork)
            nn.setBlobPath(self.blob)
            nn.setNumInferenceThreads(2)
            nn.input.setBlocking(False)
            nn.input.setQueueSize(1)
            cam.preview.link(nn.input)
            out("nn", nn.out)
        return p

    def open(self):
        dev = dai.Device(self.pipeline())
        self.usb = dev.getUsbSpeed().name
        self.get_logger().info(f"OAK-D Pro W {dev.getMxId()} on USB {self.usb}"
                               f"{' (USB 2 profile)' if self.usb2 else ''}, {self.W}x{self.H} @ {self.fps:g} fps"
                               f", obstacle model {'on the camera' if self.use_nn else 'off'}")
        if self.usb in ("HIGH", "FULL", "LOW") and not self.usb2:
            self.get_logger().warn("camera is on USB 2 but the USB 3 profile is running: frames will lag. Use usb:=2 or a USB 3 cable")
        if self.ir_dots > 0:
            dev.setIrLaserDotProjectorIntensity(self.ir_dots)
        calib = dev.readCalibration()
        K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, self.W, self.H))
        D = list(calib.getDistortionCoefficients(dai.CameraBoardSocket.CAM_A))[:8]
        info = CameraInfo()
        info.width, info.height = self.W, self.H
        info.distortion_model = "rational_polynomial"
        info.d = [float(x) for x in D]
        info.k = [float(x) for x in K.flatten()]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [float(K[0, 0]), 0.0, float(K[0, 2]), 0.0, 0.0, float(K[1, 1]), float(K[1, 2]), 0.0, 0.0, 0.0, 1.0, 0.0]
        self.info = info
        self.publish_imu_tf(calib)
        self.q = {n: dev.getOutputQueue(n, maxSize=s, blocking=False)
                  for n, s in (("rgb", 2), ("depth", 2), ("imu", 50)) + ((("nn", 2),) if self.use_nn else ())}
        self.temp = None
        return dev

    def publish_imu_tf(self, calib):
        """IMU position + axes relative to the color camera, from the OAK's factory calibration
        (VIGS-Fusion fuses IMU and camera, so it needs the real rotation). Fallback: the IMU axes = the 'oak' body."""
        T = None
        try:
            T = np.array(calib.getImuToCameraExtrinsics(dai.CameraBoardSocket.CAM_A, True), float)   # cam <- imu, cm
            T[:3, 3] /= 100.0
            src = "factory calibration"
        except Exception as e:  # noqa: BLE001
            src = f"no IMU calibration on this OAK ({e})"
        if T is None or T.shape != (4, 4):
            T = np.eye(4)
            R = np.array(self.imu_to_camera).reshape(3, 3)
            if abs(abs(np.linalg.det(R)) - 1) < 0.05:
                T[:3, :3] = R
                src += "; using imu_to_camera from perception.yaml (tests/imu_axes.py)"
            else:
                T[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])  # = camera body
                src += ("; IMU axes NOT MEASURED, assumed = camera body. VIGS-Fusion needs the real ones: "
                        "run ./robocar26.sh python3 /ws/tests/imu_axes.py once")
        R = T[:3, :3]
        w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
        if w > 1e-6:
            q = ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
        else:                                       # 180° turn: largest diagonal
            i = int(np.argmax(np.diag(R)))
            j, k = (i + 1) % 3, (i + 2) % 3
            r = math.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k]))
            v = [0.0, 0.0, 0.0]
            v[i], v[j], v[k] = r / 2, (R[j, i] + R[i, j]) / (2 * r), (R[k, i] + R[i, k]) / (2 * r)
            q = (v[0], v[1], v[2], (R[k, j] - R[j, k]) / (2 * r))
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = RGB_FRAME, IMU_FRAME
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(x) for x in T[:3, 3])
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = (float(x) for x in q)
        self.tf_static = StaticTransformBroadcaster(self)
        self.tf_static.sendTransform(t)
        self.get_logger().info(f"IMU -> color camera: {src}, t = {np.round(T[:3, 3], 4)} m")

    # ------------------------------------------------------------------ publishing
    _wall_offset = None

    @classmethod
    def stamp_of(cls, ts):
        """depthai timestamps use the host's monotonic clock; convert to ROS (wall) time. The wall-minus-monotonic
        offset is measured once (and only re-measured on a real clock step > 0.5 s): measuring it per message made
        the stamps jitter by milliseconds, which sent ~1 in 10^4 IMU stamps backwards and corrupted VIGS's IMU."""
        off = time.time() - time.monotonic()
        if cls._wall_offset is None or abs(off - cls._wall_offset) > 0.5:
            cls._wall_offset = off
        t = ts.total_seconds() + cls._wall_offset
        return Time(sec=int(t), nanosec=int((t % 1) * 1e9))

    def image(self, arr, enc, stamp):
        m = Image()
        m.header.stamp, m.header.frame_id = stamp, RGB_FRAME
        m.height, m.width = arr.shape[:2]
        m.encoding = enc
        m.step = arr.strides[0]
        m.data = arr.tobytes()
        return m

    def publish_depth(self, depth, stamp):
        self.pub_depth.publish(self.image(depth, "16UC1", stamp))
        self.info.header.stamp = stamp
        self.pub_depth_info.publish(self.info)
        self.counts["depth"] += 1

    def pair_depth(self, flush_age=0.05):
        """publish waiting depth frames with the timestamp of their color frame (within half a frame), so color +
        depth are an exact pair for SLAM; a depth frame whose color doesn't come within flush_age goes out alone."""
        now = time.monotonic()
        while self.depth_wait:
            t, depth, stamp = self.depth_wait[0]
            best = min(self.color_ts, key=lambda c: abs(c[0] - t), default=None)
            if best is not None and abs(best[0] - t) < 0.5 / 15:
                self.publish_depth(depth, best[1])
                self.paired += 1
            elif now - t > flush_age:
                self.publish_depth(depth, stamp)
            else:
                break
            self.depth_wait.popleft()

    def loop(self):
        self.last_imu_t = -1.0
        self.color_ts = deque(maxlen=4)        # (device time, ROS stamp) of the last color frames
        self.depth_wait = deque()
        self.paired = 0
        while self.running and rclpy.ok():
            busy = False
            try:
                for f in self.q["rgb"].tryGetAll():
                    busy = True
                    stamp = self.stamp_of(f.getTimestamp())
                    self.color_ts.append((f.getTimestamp().total_seconds(), stamp))
                    bgr = (cv2.imdecode(f.getData(), cv2.IMREAD_COLOR) if self.usb2 else f.getCvFrame())
                    self.pub_rgb.publish(self.image(bgr, "bgr8", stamp))
                    if self.pub_mono.get_subscription_count():
                        self.pub_mono.publish(self.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), "mono8", stamp))
                    self.info.header.stamp, self.info.header.frame_id = stamp, RGB_FRAME
                    self.pub_rgb_info.publish(self.info)
                    self.counts["rgb"] += 1
                for f in self.q["depth"].tryGetAll():
                    busy = True
                    self.depth_wait.append((f.getTimestamp().total_seconds(), f.getFrame(), self.stamp_of(f.getTimestamp())))
                self.pair_depth()
                for pkt in self.q["imu"].tryGetAll():
                    busy = True
                    for p in pkt.packets:
                        a, g = p.acceleroMeter, p.gyroscope
                        tg = g.getTimestamp().total_seconds()
                        if tg <= self.last_imu_t:      # never publish an IMU sample older than the last one
                            continue
                        self.last_imu_t = tg
                        m = Imu()
                        m.header.stamp, m.header.frame_id = self.stamp_of(g.getTimestamp()), IMU_FRAME
                        m.orientation_covariance[0] = -1.0
                        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = g.x, g.y, g.z
                        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = a.x, a.y, a.z
                        self.pub_imu.publish(m)
                        self.counts["imu"] += 1
                if self.use_nn:
                    for n in self.q["nn"].tryGetAll():
                        busy = True
                        self.publish_nn(n)
            except RuntimeError as e:          # camera unplugged / crashed
                self.get_logger().error(f"camera stopped: {e}")
                self.running = False
                rclpy.try_shutdown()
                return
            if not busy:
                time.sleep(0.002)

    def publish_nn(self, n):
        stamp = self.stamp_of(n.getTimestamp())
        raw = np.asarray(n.getData())               # raw FP16 bytes: ~100x cheaper than getLayerFp16 (Python lists)
        layers = {}
        for t in n.getAllLayers():
            count = int(np.prod(t.dims))
            layers[t.name] = np.frombuffer(raw, np.float16, count, offset=t.offset).astype(np.float32)
        dets = decode_seg(*split_layers(layers), self.conf_near, self.conf_far, self.near_row)
        # tracks first, then obstacles/people on top, so objects keep their pixels where they overlap the track
        dets.sort(key=lambda d: d[0] != TRACK)
        inst = np.zeros((NN_H, NN_W), np.uint8)
        want_cls = self.pub_cls.get_subscription_count() > 0
        cls = np.zeros((NN_H, NN_W), np.uint8) if want_cls else None
        arr = Detection2DArray()
        arr.header.stamp, arr.header.frame_id = stamp, RGB_FRAME
        sx, sy = self.W / NN_W, self.H / NN_H
        for k, (c, s, (x1, y1, x2, y2), mask) in enumerate(dets[:254], start=1):
            inst[mask > 0] = k
            if want_cls:
                cls[mask > 0] = CLASS_VALUE[c]
            d = Detection2D()
            d.header = arr.header
            d.id = str(k)
            d.bbox.center.position.x, d.bbox.center.position.y = (x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy
            d.bbox.size_x, d.bbox.size_y = (x2 - x1) * sx, (y2 - y1) * sy
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = CLASS_NAMES[c], float(s)
            d.results.append(h)
            arr.detections.append(d)
        self.pub_det.publish(arr)
        self.pub_inst.publish(self.image(inst, "mono8", stamp))
        if want_cls:
            self.pub_cls.publish(self.image(cls, "mono8", stamp))
        self.counts["nn"] += 1

    def status(self):
        now = time.monotonic()
        dt = now - self.last_t
        rates = {k: round((self.counts[k] - self.last_counts[k]) / dt, 1) for k in self.counts}
        self.last_counts, self.last_t = dict(self.counts), now
        try:
            self.temp = round(self.device.getChipTemperature().average, 1)
        except Exception:  # noqa: BLE001
            pass
        self.pub_status.publish(String(data=json.dumps({"usb": self.usb, "profile": "usb2" if self.usb2 else "hires" if self.hires else "usb3",
                                                        "fps": rates, "chip_temp_c": self.temp,
                                                        "depth_paired_pct": round(100 * getattr(self, "paired", 0) / max(1, self.counts["depth"]))})))

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.device.close()


def main():
    rclpy.init()
    node = OakNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
