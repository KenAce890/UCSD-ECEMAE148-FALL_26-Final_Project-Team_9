"""Overlay synth labels on their frames: green track, orange obstacles, magenta people.  synth_view.py DIR OUT.jpg [N]"""
import json, os, sys
import numpy as np
from PIL import Image
D, OUT = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
COL = {0: (255, 140, 0), 1: (255, 0, 255), 2: (0, 200, 0)}
tiles = []
for f in sorted(os.listdir(os.path.join(D, "images")))[:N]:
    k = f[:-4]
    im = np.array(Image.open(os.path.join(D, "images", f))).astype(np.float32)
    inst = np.array(Image.open(os.path.join(D, "inst", k + ".png")))
    meta = json.load(open(os.path.join(D, "meta", k + ".json")))["classes"]
    for i, c in meta.items():
        m = inst == int(i); im[m] = 0.5 * im[m] + 0.5 * np.array(COL[c])
    tiles.append(im.astype(np.uint8))
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
Image.fromarray(np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])).resize((960, 300 * (len(tiles) // 2))).save(OUT)
