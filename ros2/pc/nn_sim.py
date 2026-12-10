#!/usr/bin/env python3
"""The OAK's on-chip model, on the PC, for the Isaac Sim car: runs the deployed ONNX (same YOLO11n-seg, same
classes, same confidence rules as oak_node) on each /oak/rgb/image_raw frame and publishes exactly what oak_node
publishes from the chip: /oak/nn/detections (id = object number), /oak/nn/instances (mono8 416x256 object numbers)
and /oak/nn/classes (1 track, 2 obstacle, 3 person). Stamped like the frame it saw. Like the chip, it skips frames
while busy (the real model runs ~15-17/s), and can add the chip's latency (--latency, default 0).
  python3 nn_sim.py --model robocar26_yolo11n_seg_256x416.onnx [--max-fps 17] [--latency 0.0]"""
import argparse, threading, time
import cv2, numpy as np, onnxruntime as ort, rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from robocar26_perception.yolo_seg import CLASS_NAMES, NN_H, NN_W, OBSTACLE, PERSON, TRACK, decode_seg

CLASS_VALUE = {TRACK: 1, OBSTACLE: 2, PERSON: 3}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--max-fps", type=float, default=17.0, help="the OAK runs the model at ~15-17/s")
ap.add_argument("--latency", type=float, default=0.0, help="extra delay before publishing, s")
ap.add_argument("--conf-near", type=float, default=0.25); ap.add_argument("--conf-far", type=float, default=0.45)
ap.add_argument("--near-row", type=float, default=0.62)
a, _ = ap.parse_known_args()

so = ort.SessionOptions(); so.intra_op_num_threads = 4
net = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
inp = net.get_inputs()[0].name
rclpy.init(); node = rclpy.create_node("nn_sim")
pub_det = node.create_publisher(Detection2DArray, "oak/nn/detections", 10)
pub_inst = node.create_publisher(Image, "oak/nn/instances", 10)
pub_cls = node.create_publisher(Image, "oak/nn/classes", qos_profile_sensor_data)
busy = threading.Lock(); st = {"n": 0, "skip": 0, "t_last": 0.0, "ms": []}

def mono(a_, hdr):
    m = Image(); m.header = hdr; m.height, m.width = a_.shape; m.encoding, m.step, m.data = "mono8", a_.shape[1], a_.tobytes()
    return m

def cb(m):
    now = time.monotonic()
    if now - st["t_last"] < 1.0 / a.max_fps or not busy.acquire(blocking=False):
        st["skip"] += 1; return
    try:
        st["t_last"] = now
        bgr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
        t0 = time.perf_counter()
        blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (NN_W, NN_H)), 1 / 255.0, swapRB=True)
        o = net.run(None, {inp: blob})
        out0 = [x for x in o if x.ndim == 3][0]; out1 = [x for x in o if x.ndim == 4][0]
        dets = decode_seg(out0, out1, a.conf_near, a.conf_far, a.near_row)
        st["ms"].append((time.perf_counter() - t0) * 1000)
        dets.sort(key=lambda d: d[0] != TRACK)
        inst = np.zeros((NN_H, NN_W), np.uint8); cls = np.zeros((NN_H, NN_W), np.uint8)
        arr = Detection2DArray(); arr.header = m.header
        sx, sy = m.width / NN_W, m.height / NN_H
        for k, (c, s, (x1, y1, x2, y2), mask) in enumerate(dets[:254], start=1):
            inst[mask > 0] = k; cls[mask > 0] = CLASS_VALUE[c]
            d = Detection2D(); d.header = arr.header; d.id = str(k)
            d.bbox.center.position.x, d.bbox.center.position.y = (x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy
            d.bbox.size_x, d.bbox.size_y = (x2 - x1) * sx, (y2 - y1) * sy
            h = ObjectHypothesisWithPose(); h.hypothesis.class_id, h.hypothesis.score = CLASS_NAMES[c], float(s)
            d.results.append(h); arr.detections.append(d)
        if a.latency > 0: time.sleep(a.latency)
        pub_det.publish(arr); pub_inst.publish(mono(inst, m.header)); pub_cls.publish(mono(cls, m.header))
        st["n"] += 1
    finally:
        busy.release()

node.create_subscription(Image, "oak/rgb/image_raw", cb, qos_profile_sensor_data)
def report():
    ms = st["ms"][-200:]
    node.get_logger().info(f"model results {st['n']}, frames skipped {st['skip']}, model {np.mean(ms) if ms else 0:.0f} ms")
node.create_timer(10.0, report)
from rclpy.executors import MultiThreadedExecutor
ex = MultiThreadedExecutor(2); ex.add_node(node); ex.spin()
