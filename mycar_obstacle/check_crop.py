#!/usr/bin/env python3
"""
Save a few tub images with the training crop (ROI_CROP_TOP/BOTTOM from myconfig.py) drawn on,
so you can check it cuts off the sky/background but keeps the track lines.

    python check_crop.py data            # writes crop_check.jpg
    python check_crop.py data --n 8
"""
import argparse
import glob
import os

import cv2
import numpy as np

import donkeycar as dk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tub", help="tub folder, e.g. data")
    ap.add_argument("--n", type=int, default=6, help="how many images, spread over the tub")
    ap.add_argument("--out", default="crop_check.jpg")
    args = ap.parse_args()

    cfg = dk.load_config(myconfig="myconfig.py")
    files = sorted(glob.glob(os.path.join(args.tub, "images", "*_cam_image_array_.jpg")),
                   key=lambda p: int(os.path.basename(p).split("_")[0]))
    if not files:
        raise SystemExit(f"no images in {args.tub}/images")
    picks = [files[i] for i in np.linspace(0, len(files) - 1, args.n).astype(int)]

    tiles = []
    for p in picks:
        img = cv2.imread(p)
        h = img.shape[0]
        top, bottom = cfg.ROI_CROP_TOP, h - cfg.ROI_CROP_BOTTOM
        shade = img.copy()
        shade[:top] //= 3
        shade[bottom:] //= 3
        cv2.line(shade, (0, top), (img.shape[1], top), (0, 0, 255), 1)
        tiles.append(cv2.resize(shade, (img.shape[1] * 3, h * 3), interpolation=cv2.INTER_NEAREST))
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(args.out, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    print(f"ROI_CROP_TOP={cfg.ROI_CROP_TOP}: wrote {args.out} (darkened rows are cut before the model)")


if __name__ == "__main__":
    main()
