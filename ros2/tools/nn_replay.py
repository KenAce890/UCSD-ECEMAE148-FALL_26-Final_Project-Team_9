#!/usr/bin/env python3
"""Run the camera's model on recorded color frames (bag replay) and publish what the OAK would have:
/oak/nn/classes (mono8 416x256: 0 nothing, 1 track, 2 obstacle, 3 person), stamped like the frame it saw.
Recordings don't contain the model's output, and VIGS needs /oak/nn/classes to keep people (moving: ghosts) out of
the splat. Runs the ONNX of the deployed model with ONNX Runtime on the CPU (OpenCV 4.6's DNN can't load YOLO11;
onnxruntime is installed on the T7: pip install --target /data/pylib onnxruntime); skips frames while busy (VIGS takes the
nearest mask within 0.25 s, so a few per second is enough at a 0.5x replay).
  python3 /ws/tools/nn_replay.py [/data/models/robocar26_yolo11n_seg_256x416.onnx]"""
import sys, threading
sys.path.append("/data/pylib")             # last: the system numpy/cv2 stay in charge
import onnxruntime as ort
import cv2, numpy as np, rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from robocar26_perception.yolo_seg import NN_H, NN_W, OBSTACLE, PERSON, TRACK, decode_seg

VAL = {TRACK: 1, OBSTACLE: 2, PERSON: 3}
model = sys.argv[1] if len(sys.argv) > 1 else "/data/models/robocar26_yolo11n_seg_256x416.onnx"
so = ort.SessionOptions(); so.intra_op_num_threads = 2     # leave the other cores to VIGS / the replay
net = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
inp = net.get_inputs()[0].name
rclpy.init(); node = rclpy.create_node("nn_replay")
pub = node.create_publisher(Image, "/oak/nn/classes", qos_profile_sensor_data)
busy = threading.Lock(); st = {"n": 0, "skip": 0}

def classes(bgr):
    blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (NN_W, NN_H)), 1 / 255.0, swapRB=True)
    o = net.run(None, {inp: blob})
    out0 = [x for x in o if x.ndim == 3][0]; out1 = [x for x in o if x.ndim == 4][0]
    dets = decode_seg(out0, out1, 0.25, 0.45, 0.62)
    dets.sort(key=lambda d: d[0] != TRACK)          # objects drawn over the track
    cls = np.zeros((NN_H, NN_W), np.uint8)
    for c, s, box, mask in dets:
        cls[mask > 0] = VAL[c]
    return cls

def cb(m):
    if not busy.acquire(blocking=False):
        st["skip"] += 1; return
    try:
        bgr = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
        cls = classes(bgr)
        out = Image(); out.header = m.header; out.height, out.width = NN_H, NN_W
        out.encoding, out.step, out.data = "mono8", NN_W, cls.tobytes()
        pub.publish(out); st["n"] += 1
    finally:
        busy.release()

node.create_subscription(Image, "/oak/rgb/image_raw", cb, qos_profile_sensor_data)
node.create_timer(30.0, lambda: node.get_logger().info(f"masks published {st['n']}, frames skipped {st['skip']}"))
if __name__ == "__main__":
    if len(sys.argv) > 2:                            # self-test on a jpg: python3 nn_replay.py MODEL IMG OUT
        c = classes(cv2.imread(sys.argv[2])); cv2.imwrite(sys.argv[3], c * 80); print("classes", np.unique(c, return_counts=True)); sys.exit()
    rclpy.spin(node)
