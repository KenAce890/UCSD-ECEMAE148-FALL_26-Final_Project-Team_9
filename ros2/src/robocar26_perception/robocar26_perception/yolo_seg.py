"""YOLO11n-seg output decoding (same as mycar_obstacle/obstacle_avoid.py decode_seg, replay-tested).
Model: 416x256 input = the whole color view scaled (16:10), classes obstacle / person / racetrack."""
import cv2
import numpy as np

CLASS_NAMES = ["obstacle", "person", "racetrack"]
NUM_CLASSES = len(CLASS_NAMES)
OBSTACLE, PERSON, TRACK = 0, 1, 2
NN_W, NN_H = 416, 256


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def split_layers(layers):
    """dict of flat FP16 layers from the OAK -> (out0 [1, 4+nc+32, N], out1 [1, 32, NN_H/4, NN_W/4])."""
    psize = 32 * (NN_H // 4) * (NN_W // 4)
    out1 = [v for v in layers.values() if v.size == psize][0].reshape(1, 32, NN_H // 4, NN_W // 4)
    out0 = [v for v in layers.values() if v.size != psize][0].reshape(1, 4 + NUM_CLASSES + 32, -1)
    return out0, out1


def decode_seg(out0, out1, conf_near, conf_far, near_row, iou=0.45):
    """-> list of (class_id, score, (x1, y1, x2, y2), mask[NN_H, NN_W] uint8 0/1).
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
    off = (cls * 10000.0)[:, None]          # class-aware NMS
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
