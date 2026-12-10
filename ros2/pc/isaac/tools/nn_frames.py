"""Run the car's model (ONNX, same decode as oak_node) on saved sim frames; print detections per frame and
save an overlay grid.  usage (ROS env sourced): nn_frames.py MODEL OUT.jpg FRAME.jpg [...]"""
import sys
import cv2, numpy as np, onnxruntime as ort
from robocar26_perception.yolo_seg import CLASS_NAMES, NN_H, NN_W, OBSTACLE, PERSON, TRACK, decode_seg

net = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); inp = net.get_inputs()[0].name
COL = {TRACK: (0, 200, 0), OBSTACLE: (0, 140, 255), PERSON: (255, 0, 255)}
tiles = []
for f in sys.argv[3:]:
    bgr = cv2.imread(f)
    o = net.run(None, {inp: cv2.dnn.blobFromImage(cv2.resize(bgr, (NN_W, NN_H)), 1 / 255.0, swapRB=True)})
    dets = decode_seg([x for x in o if x.ndim == 3][0], [x for x in o if x.ndim == 4][0], 0.25, 0.45, 0.62)
    vis = cv2.resize(bgr, (NN_W, NN_H)).copy()
    for c, s, (x1, y1, x2, y2), m in dets:
        vis[m > 0] = (0.5 * vis[m > 0] + 0.5 * np.array(COL[c])).astype(np.uint8)
        if c != TRACK:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COL[c], 1)
            cv2.putText(vis, f"{CLASS_NAMES[c]} {s:.2f}", (int(x1), max(10, int(y1) - 2)), 0, 0.4, COL[c], 1)
    print(f.split("/")[-1], [(CLASS_NAMES[c], round(float(s), 2)) for c, s, *_ in dets])
    tiles.append(vis)
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(sys.argv[2], np.vstack(rows))
