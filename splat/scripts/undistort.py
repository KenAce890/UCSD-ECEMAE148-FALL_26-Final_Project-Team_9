"""Undistort OAK-D RGB frames to pinhole, using SRC_DIR/camera.json (from the bag's /oak/rgb/camera_info,
rational_polynomial = OpenCV k1 k2 p1 p2 k3 k4 k5 k6) written by extract_frames.py.
usage: undistort.py SRC_DIR OUT_DIR [--preview PATH] [--alpha A]"""
import json, sys, os, glob, argparse
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--preview"); ap.add_argument("--alpha", type=float, default=0.0)
a = ap.parse_args()

cam = json.load(open(f"{a.src}/camera.json"))
W, H = cam["width"], cam["height"]
K = np.array(cam["K"], dtype=np.float64)
D = np.array(cam["D"], dtype=np.float64)  # OpenCV order: k1 k2 p1 p2 k3 k4 k5 k6
newK, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), a.alpha, (W, H), centerPrincipalPoint=True)
m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (W, H), cv2.CV_16SC2)
# validity: undistort an all-white image
valid = cv2.remap(np.full((H, W), 255, np.uint8), m1, m2, cv2.INTER_NEAREST, borderValue=0)
print("newK fx fy cx cy:", newK[0, 0], newK[1, 1], newK[0, 2], newK[1, 2], "| valid px frac:", round((valid > 0).mean(), 4))
print("HFOV deg: %.1f -> %.1f" % (2 * np.degrees(np.arctan(W / 2 / K[0, 0])), 2 * np.degrees(np.arctan(W / 2 / newK[0, 0]))))

if a.preview:
    ims = []
    n = len(glob.glob(f"{a.src}/images/*.jpg"))
    for i in (0, n // 2):
        im = cv2.imread(f"{a.src}/images/frame_{i:05d}.jpg")
        u = cv2.remap(im, m1, m2, cv2.INTER_LINEAR)
        ims.append(np.hstack([cv2.resize(im, (640, 400)), cv2.resize(u, (640, 400))]))
    cv2.imwrite(a.preview, np.vstack(ims))
    sys.exit()

os.makedirs(f"{a.out}/images", exist_ok=True)
files = sorted(glob.glob(f"{a.src}/images/*.jpg"))
for f in files:
    u = cv2.remap(cv2.imread(f), m1, m2, cv2.INTER_LINEAR)
    cv2.imwrite(f"{a.out}/images/{os.path.basename(f)}", u, [cv2.IMWRITE_JPEG_QUALITY, 95])
json.dump({"w": W, "h": H, "fl_x": newK[0, 0], "fl_y": newK[1, 1], "cx": newK[0, 2], "cy": newK[1, 2],
           "orig_K": K.tolist(), "orig_D": D.tolist(), "alpha": a.alpha},
          open(f"{a.out}/pinhole.json", "w"), indent=1)
print("undistorted", len(files), "frames ->", a.out)
