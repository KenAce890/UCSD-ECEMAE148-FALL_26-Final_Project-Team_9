#!/usr/bin/env python3
"""YOLO-seg dataset for fine-tuning the obstacle model: Isaac synthetic frames + real OAK frames.

  synth frames (synth.py): obstacle / person instances from the sim's geometry (exact), racetrack from the current
           model (the teacher: it segments the track at ~0.95 and follows the team's labelling), minus the obstacle /
           person pixels; the teacher's own obstacles are kept where they do not overlap a geometric one (the
           courtyard's planters, benches: the scene has no geometry for those); teacher people are dropped (the sim
           knows exactly where its people are).
  real frames: OAK images from the car's bags (dataset1), labelled by the teacher alone (keeps the model where it is
           on real images while the synth frames teach the new objects).
Classes as on the car: 0 obstacle, 1 person, 2 racetrack.
  make_yolo_labels.py --model robocar26.onnx --synth DIR [--synth DIR2] --real DIR_OF_JPGS --out DATASET [--real-every 3]
"""
import argparse, json, os, random, shutil
import cv2, numpy as np, onnxruntime as ort
from robocar26_perception.yolo_seg import NN_H, NN_W, OBSTACLE, PERSON, TRACK, decode_seg

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--synth", action="append", default=[])
ap.add_argument("--real", default="")
ap.add_argument("--real-every", type=int, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--val", type=float, default=0.1)
a = ap.parse_args()
net = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"]); inp = net.get_inputs()[0].name

def teacher(bgr):
    o = net.run(None, {inp: cv2.dnn.blobFromImage(cv2.resize(bgr, (NN_W, NN_H)), 1 / 255.0, swapRB=True)})
    return decode_seg([x for x in o if x.ndim == 3][0], [x for x in o if x.ndim == 4][0], 0.25, 0.45, 0.62)

def polys(mask, min_area=12):
    """instance mask (NN_H x NN_W) -> list of normalized polygons (one per connected part)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area or len(c) < 3: continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float64)
        if len(c) < 3: continue
        out.append(np.c_[c[:, 0] / NN_W, c[:, 1] / NN_H].ravel())
    return out

def write(name, bgr, insts, split):
    cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(a.out, "labels", split, name + ".txt"), "w") as f:
        for c, m in insts:
            for p in polys(m): f.write(f"{c} " + " ".join(f"{v:.5f}" for v in p) + "\n")

for s in ("train", "val"):
    for d in ("images", "labels"): os.makedirs(os.path.join(a.out, d, s), exist_ok=True)
rng = random.Random(0); stats = {"synth": 0, "real": 0, "geo_obst": 0, "geo_person": 0, "teacher_obst_kept": 0}
for sd in a.synth:
    for f in sorted(os.listdir(os.path.join(sd, "images"))):
        k = f[:-4]
        bgr = cv2.imread(os.path.join(sd, "images", f))
        inst = cv2.resize(cv2.imread(os.path.join(sd, "inst", k + ".png"), cv2.IMREAD_UNCHANGED), (NN_W, NN_H), interpolation=cv2.INTER_NEAREST)
        meta = json.load(open(os.path.join(sd, "meta", k + ".json")))["classes"]
        geo = [(c, inst == int(i)) for i, c in meta.items() if c in (OBSTACLE, PERSON)]
        geo = [(c, m) for c, m in geo if m.sum() >= 12]
        occ = np.zeros((NN_H, NN_W), bool)
        for _, m in geo: occ |= m
        out = list(geo)
        for c, sc, box, m in teacher(bgr):
            m = m > 0
            if c == TRACK:
                out.append((TRACK, m & ~occ))
            elif c == OBSTACLE and (m & occ).sum() < 0.3 * max(m.sum(), 1):
                out.append((OBSTACLE, m & ~occ)); stats["teacher_obst_kept"] += 1
        stats["geo_obst"] += sum(c == OBSTACLE for c, _ in geo); stats["geo_person"] += sum(c == PERSON for c, _ in geo)
        write(f"synth_{os.path.basename(sd.rstrip('/'))}_{k}", bgr, out, "val" if rng.random() < a.val else "train")
        stats["synth"] += 1
if a.real:
    fs = sorted(f for f in os.listdir(a.real) if f.endswith((".jpg", ".png")))[::a.real_every]
    for f in fs:
        bgr = cv2.imread(os.path.join(a.real, f))
        if bgr is None or bgr.shape[:2] != (400, 640): continue
        write("real_" + f[:-4], bgr, [(c, m > 0) for c, sc, box, m in teacher(bgr)], "val" if rng.random() < a.val else "train")
        stats["real"] += 1
with open(os.path.join(a.out, "data.yaml"), "w") as f:
    f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: obstacle\n  1: person\n  2: racetrack\n")
print(json.dumps(stats))
