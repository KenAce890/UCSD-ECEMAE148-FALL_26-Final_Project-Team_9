#!/usr/bin/env python3
"""
Turn one or more splat_runs/run_* folders into a clean image set for nerfstudio.

Drops blurry frames (sharpness well below the run's median) and, optionally, frames where
the car was standing still (nearly identical to the previous kept frame), then copies the
rest into OUT/images with continuous numbering. Depth PNGs are copied to OUT/depth if present.

Usage (on the Pi or the PC):
    python prep_splat.py splat_runs/run_20261202_* --out track_splat
    python prep_splat.py splat_runs/run_A splat_runs/run_B --out track_splat --min-rel-sharp 0.5

Then on the PC:
    ns-process-data images --data track_splat/images --output-dir track_data
    ns-train splatfacto --data track_data
"""
import argparse
import csv
import os
import shutil
import statistics

import cv2
import numpy as np


def small_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (160, 100), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run_* folders made by the car")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-rel-sharp", type=float, default=0.4,
                    help="drop frames sharper than less than this fraction of the run median")
    ap.add_argument("--min-change", type=float, default=2.0,
                    help="drop frames whose mean pixel change from the last kept frame is below this "
                         "(car stopped); 0 keeps all")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    n_out = n_blur = n_still = 0
    with open(os.path.join(args.out, "sources.csv"), "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["out_frame", "run", "frame", "unix_time_ms", "sharpness"])
        for run in args.runs:
            with open(os.path.join(run, "frames.csv")) as rf:
                rows = list(csv.DictReader(rf))
            if not rows:
                continue
            med = statistics.median(float(r["sharpness"]) for r in rows)
            prev = None
            for r in rows:
                name = f"frame_{int(r['frame']):05d}"
                src = os.path.join(run, "images", name + ".jpg")
                if not os.path.exists(src):
                    continue
                if float(r["sharpness"]) < args.min_rel_sharp * med:
                    n_blur += 1
                    continue
                if args.min_change > 0:
                    g = small_gray(src)
                    if prev is not None and np.abs(g - prev).mean() < args.min_change:
                        n_still += 1
                        continue
                    prev = g
                dst = f"frame_{n_out:05d}"
                shutil.copy2(src, os.path.join(args.out, "images", dst + ".jpg"))
                dsrc = os.path.join(run, "depth", name + ".png")
                if os.path.exists(dsrc):
                    os.makedirs(os.path.join(args.out, "depth"), exist_ok=True)
                    shutil.copy2(dsrc, os.path.join(args.out, "depth", dst + ".png"))
                log.writerow([n_out, os.path.basename(run.rstrip("/")), r["frame"],
                              r["unix_time_ms"], r["sharpness"]])
                n_out += 1
            calib = os.path.join(run, "calibration.json")
            if os.path.exists(calib) and not os.path.exists(os.path.join(args.out, "calibration.json")):
                shutil.copy2(calib, args.out)

    print(f"{n_out} frames -> {args.out}/images  (dropped {n_blur} blurry, {n_still} stationary)")
    if n_out < 100:
        print("Warning: under ~100 frames is usually too few for a good splat; drive more laps.")


if __name__ == "__main__":
    main()
