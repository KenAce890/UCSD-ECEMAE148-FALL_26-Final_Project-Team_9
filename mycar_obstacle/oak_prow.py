"""
Donkeycar camera part for the Luxonis OAK-D Pro W (depthai 2.x, tested API level 2.33).

Only one process can open the OAK, so this one part does both jobs:

  1. Drive loop / training data: every frame is resized to IMAGE_W x IMAGE_H and handed to
     donkeycar as cam/image_array (RGB), plus cam/depth_array (16-bit mm, same size).
     The tub writer records these like any donkeycar camera.

  2. Gaussian-splat capture: while the car is recording (or always, see SPLAT_MODE), full
     1280x800 color frames are saved a few times per second, with depth aligned to the color
     image, in the same layout as jetson-nano-code/oak/oakprowide_record_pi.py:

        splat_runs/run_YYYYmmdd_HHMMSS/
          images/frame_00000.jpg   full-res color (feed to ns-process-data)
          depth/frame_00000.png    16-bit depth in mm, aligned to color (if depth enabled)
          frames.csv               frame, unix_time_ms (matches tub _timestamp_ms), sharpness, ...
          calibration.json         factory intrinsics/distortion

Why not the stock donkeycar OakD part: it asks the color camera for 13 MP, which the
Pro W's OV9782 (1280x800, global shutter) does not have, and it can only output one size.

Self test (no car needed, wheels can stay on the ground):
    python oak_prow.py --seconds 10            # prints fps, saves a splat run
    python oak_prow.py --seconds 10 --no-depth
"""
import csv
import os
import queue
import threading
import time
from datetime import datetime, timedelta

import cv2
import depthai as dai
import numpy as np

SENSOR_W, SENSOR_H = 1280, 800     # OV9782 full frame (16:10)
MONO_W, MONO_H = 640, 400          # OV9282 at 400P


def sharpness(bgr):
    """Variance of the Laplacian on a half-size grayscale image; higher = sharper."""
    g = cv2.cvtColor(cv2.resize(bgr, (SENSOR_W // 2, SENSOR_H // 2)), cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var()


class OakDProW:
    def __init__(self, image_w=160, image_h=100, fps=20,
                 enable_depth=True, ir_dots=0.0,
                 max_exposure_us=4000, exposure_us=None, iso=800,
                 bgr2rgb=True, device_id=None,
                 splat_mode="recording", splat_dir="splat_runs", splat_fps=4.0,
                 jpeg_quality=95, splat_save_depth=True):
        self.image_w, self.image_h = image_w, image_h
        self.enable_depth = enable_depth
        self.bgr2rgb = bgr2rgb
        self.splat_mode = splat_mode            # "recording" | "always" | "off"
        self.splat_dir = splat_dir
        self.splat_period = 1.0 / splat_fps if splat_fps > 0 else None
        self.jpeg_quality = jpeg_quality
        self.splat_save_depth = splat_save_depth and enable_depth

        # latest outputs for the drive loop
        self.image = np.zeros((image_h, image_w, 3), dtype=np.uint8)
        self.depth = np.zeros((image_h, image_w), dtype=np.uint16) if enable_depth else None
        self.lock = threading.Lock()
        self.frames = 0
        self.recording = splat_mode == "always"
        self.last_splat = 0.0

        # splat writer state
        self.splat_q = queue.Queue(maxsize=16)
        self.splat_dropped = 0
        self.splat_saved = 0
        self.blurry = 0
        self.run_path = None
        self.calibration = None

        self.device = self._open(device_id, fps, ir_dots, max_exposure_us, exposure_us, iso)
        self.out_q = self.device.getOutputQueue("out", maxSize=2, blocking=False)

        self.running = True
        self.writer = threading.Thread(target=self._splat_writer, daemon=True)
        self.writer.start()

        # wait for the first frame so the drive loop and tub never see a blank image
        t0 = time.time()
        while self.frames == 0 and time.time() - t0 < 5:
            self._poll()
        if self.frames == 0:
            raise RuntimeError("OAK-D Pro W produced no frames in 5 s")

    # ------------------------------------------------------------------ setup
    def _build_pipeline(self, fps, max_exposure_us, exposure_us, iso):
        p = dai.Pipeline()

        cam = p.create(dai.node.ColorCamera)
        cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_800_P)
        cam.setFps(fps)
        if exposure_us:
            cam.initialControl.setManualExposure(exposure_us, iso)
        else:
            cam.initialControl.setAutoExposureEnable()
            cam.initialControl.setAutoExposureLimit(max_exposure_us)  # keep frames sharp while moving

        xout = p.create(dai.node.XLinkOut)
        xout.setStreamName("out")

        if self.enable_depth:
            left = p.create(dai.node.MonoCamera)
            right = p.create(dai.node.MonoCamera)
            for mono, socket in ((left, dai.CameraBoardSocket.CAM_B),
                                 (right, dai.CameraBoardSocket.CAM_C)):
                mono.setBoardSocket(socket)
                mono.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
                mono.setFps(fps)

            stereo = p.create(dai.node.StereoDepth)
            left.out.link(stereo.left)
            right.out.link(stereo.right)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)   # depth pixels line up with color
            stereo.setOutputSize(MONO_W, MONO_H)                # 16:10 like the color sensor

            sync = p.create(dai.node.Sync)                      # pair color + depth by timestamp
            sync.setSyncThreshold(timedelta(milliseconds=round(500 / fps)))
            cam.isp.link(sync.inputs["rgb"])
            stereo.depth.link(sync.inputs["depth"])
            sync.out.link(xout.input)
        else:
            cam.isp.link(xout.input)
        return p

    def _open(self, device_id, fps, ir_dots, max_exposure_us, exposure_us, iso):
        pipeline = self._build_pipeline(fps, max_exposure_us, exposure_us, iso)
        if device_id:
            dev = dai.Device(pipeline, dai.DeviceInfo(device_id))
        else:
            dev = dai.Device(pipeline)
        print(f"OAK-D Pro W: {dev.getDeviceName()} {dev.getMxId()}, USB {dev.getUsbSpeed().name}")
        if dev.getUsbSpeed() not in (dai.UsbSpeed.SUPER, dai.UsbSpeed.SUPER_PLUS):
            print("Warning: OAK is on USB 2 - use a blue USB 3 port and a USB 3 cable")
        self.calibration = dev.readCalibration()
        if ir_dots > 0 and self.enable_depth:
            try:
                dev.setIrLaserDotProjectorIntensity(ir_dots)
                print(f"IR dot projector on at {ir_dots}")
            except Exception as e:
                print(f"(Could not turn on IR dots: {e})")
        return dev

    # ------------------------------------------------------------------ capture
    def _poll(self):
        msg = self.out_q.tryGet()
        if msg is None:
            time.sleep(0.002)
            return
        if self.enable_depth:
            rgb_msg, depth_msg = msg["rgb"], msg["depth"]
        else:
            rgb_msg, depth_msg = msg, None

        full_bgr = rgb_msg.getCvFrame()            # isp is YUV420; getCvFrame converts to BGR
        full_depth = depth_msg.getFrame() if depth_msg is not None else None

        small = cv2.resize(full_bgr, (self.image_w, self.image_h), interpolation=cv2.INTER_AREA)
        if self.bgr2rgb:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        small_depth = None
        if full_depth is not None:
            small_depth = cv2.resize(full_depth, (self.image_w, self.image_h),
                                     interpolation=cv2.INTER_NEAREST)

        with self.lock:
            self.image = small
            self.depth = small_depth
            self.full_depth = full_depth     # 640x400 aligned depth, used by the obstacle model (obstacle_avoid.py)
            self.frames += 1

        now = time.time()
        if (self.recording and self.splat_period is not None
                and now - self.last_splat >= self.splat_period):
            self.last_splat = now
            item = (full_bgr, full_depth if self.splat_save_depth else None, now,
                    rgb_msg.getTimestamp().total_seconds(),
                    rgb_msg.getExposureTime().total_seconds() * 1e6,
                    rgb_msg.getSensitivity())
            try:
                self.splat_q.put_nowait(item)
            except queue.Full:
                self.splat_dropped += 1     # disk too slow; skip rather than stall the camera

    def update(self):
        while self.running:
            try:
                self._poll()
            except Exception as e:
                if self.running:
                    print(f"OAK-D Pro W read error: {e}")
                    time.sleep(0.1)

    def run_threaded(self, recording=False):
        if self.splat_mode == "recording":
            self.recording = bool(recording)
        with self.lock:
            return self.image, self.depth

    def run(self, recording=False):
        self._poll()
        return self.run_threaded(recording)

    # ------------------------------------------------------------------ splat writer
    def _start_run(self):
        self.run_path = os.path.join(self.splat_dir,
                                     "run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(os.path.join(self.run_path, "images"), exist_ok=True)
        if self.splat_save_depth:
            os.makedirs(os.path.join(self.run_path, "depth"), exist_ok=True)
        self.calibration.eepromToJsonFile(os.path.join(self.run_path, "calibration.json"))
        f = open(os.path.join(self.run_path, "frames.csv"), "w", newline="")
        log = csv.writer(f)
        log.writerow(["frame", "unix_time_ms", "device_ts", "sharpness",
                      "exposure_us", "iso", "has_depth"])
        print(f"Splat capture -> {self.run_path}")
        return f, log

    def _splat_writer(self):
        f = log = None
        n = 0
        while self.running or not self.splat_q.empty():
            try:
                bgr, depth, t, dev_ts, exp_us, iso = self.splat_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if f is None:
                f, log = self._start_run()
            name = f"frame_{n:05d}"
            cv2.imwrite(os.path.join(self.run_path, "images", name + ".jpg"), bgr,
                        [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if depth is not None:
                cv2.imwrite(os.path.join(self.run_path, "depth", name + ".png"), depth)
            s = sharpness(bgr)
            self.blurry += s < 50
            log.writerow([n, int(t * 1000), f"{dev_ts:.4f}", f"{s:.1f}",
                          f"{exp_us:.0f}", iso, depth is not None])
            f.flush()
            n += 1
            self.splat_saved = n
        if f is not None:
            f.close()

    # ------------------------------------------------------------------ shutdown
    def shutdown(self):
        self.running = False
        self.writer.join(timeout=10)
        try:
            self.device.close()
        except Exception:
            pass
        if self.run_path:
            print(f"Splat capture: {self.splat_saved} frames in {self.run_path}"
                  f" ({self.blurry} blurry, {self.splat_dropped} dropped)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="OAK-D Pro W self test")
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--splat-fps", type=float, default=4)
    ap.add_argument("--out-dir", default="splat_runs")
    a = ap.parse_args()

    cam = OakDProW(enable_depth=not a.no_depth, splat_mode="always",
                   splat_dir=a.out_dir, splat_fps=a.splat_fps)
    t = threading.Thread(target=cam.update, daemon=True)
    t.start()
    start, f0 = time.time(), cam.frames
    try:
        while time.time() - start < a.seconds:
            time.sleep(1)
            img, depth = cam.run_threaded()
            d = "" if depth is None else f", depth median {int(np.median(depth[depth > 0])) if (depth > 0).any() else 0} mm"
            print(f"  {(cam.frames - f0) / (time.time() - start):.1f} fps, image {img.shape}{d}")
    finally:
        cam.shutdown()
