"""
Camera stream for the PC (feature 8, VIGS-Fusion / live splatting runs there, not on the car).
Raw camera frames are too big for WiFi (~19 MB/s), so this sends them compressed, at `rate` per second:
  /pc/rgb/compressed          sensor_msgs/CompressedImage, JPEG             (image_transport "compressed")
  /pc/depth/compressedDepth   sensor_msgs/CompressedImage, lossless PNG mm  (image_transport "compressedDepth")
  /pc/rgb/camera_info         calibration (depth is aligned to color: same one)
The IMU (/oak/imu/data) and the poses (/tf, /odometry/filtered) are small: the PC subscribes to them directly.
On the PC, `ros2 run image_transport republish` turns them back into raw images (see pc/README.md).
Same color/depth timestamps (oak_node pairs them), so RGB-D SLAM on the PC can sync them exactly.
"""
import struct
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

DEPTH_HEADER = struct.pack("<iff", 1, 0.0, 0.0)     # compressed_depth_image_transport ConfigHeader: PNG, no quantization


class PcStream(Node):
    def __init__(self):
        super().__init__("pc_stream")
        self.rate = self.declare_parameter("rate", 10.0).value
        self.quality = self.declare_parameter("jpeg_quality", 85).value
        self.last = 0.0
        self.pending = {}
        self.pub_rgb = self.create_publisher(CompressedImage, "pc/rgb/compressed", qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(CompressedImage, "pc/depth/compressedDepth", qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, "pc/rgb/camera_info", qos_profile_sensor_data)
        self.info = None
        self.create_subscription(CameraInfo, "oak/rgb/camera_info", lambda m: setattr(self, "info", m), qos_profile_sensor_data)
        # raw bytes: only the frames sent (rate per second) are decoded
        self.create_subscription(Image, "oak/rgb/image_raw", lambda b: self.on_img("rgb", b), qos_profile_sensor_data, raw=True)
        self.create_subscription(Image, "oak/stereo/image_raw", lambda b: self.on_img("depth", b), qos_profile_sensor_data, raw=True)
        self.sent, self.bytes, self.t0 = 0, 0, time.monotonic()
        self.create_timer(5.0, self.report)

    def on_img(self, kind, b):
        k = struct.unpack_from("<iI" if b[1] == 1 else ">iI", b, 4)
        m = b
        self.pending.setdefault(k, {})[kind] = m
        for old in list(self.pending)[:-4]:
            self.pending.pop(old)
        pair = self.pending.get(k)
        if len(pair) < 2:
            return
        self.pending.pop(k)
        now = time.monotonic()
        if now - self.last < 1.0 / self.rate:
            return
        self.last = now
        rgb, dep = deserialize_message(pair["rgb"], Image), deserialize_message(pair["depth"], Image)
        bgr = np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(self.quality)])
        c = CompressedImage(header=rgb.header, format="bgr8; jpeg compressed bgr8", data=jpg.tobytes())
        d16 = np.frombuffer(dep.data, np.uint16).reshape(dep.height, dep.width)
        ok2, png = cv2.imencode(".png", d16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        d = CompressedImage(header=dep.header, format="16UC1; compressedDepth png", data=DEPTH_HEADER + png.tobytes())
        self.pub_rgb.publish(c)
        self.pub_depth.publish(d)
        if self.info is not None:
            self.info.header.stamp = rgb.header.stamp
            self.pub_info.publish(self.info)
        self.sent += 1
        self.bytes += len(c.data) + len(d.data)

    def report(self):
        dt = time.monotonic() - self.t0
        if self.sent:
            self.get_logger().info(f"to the PC: {self.sent / dt:.1f} frames/s, {self.bytes / dt / 1e6:.2f} MB/s")
        self.sent, self.bytes, self.t0 = 0, 0, time.monotonic()


def main():
    rclpy.init()
    node = PcStream()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
