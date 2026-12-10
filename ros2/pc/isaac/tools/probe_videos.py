"""Describe phone walk-around videos for photogrammetry: size, fps, length, sharpness; write a contact sheet per video.
usage: probe_videos.py VIDEO_DIR OUT_DIR"""
import sys, os, glob
import numpy as np, cv2

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for path in sorted(glob.glob(os.path.join(src, "*.MOV"))):
    cap = cv2.VideoCapture(path)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    tiles, sharp = [], []
    for k in np.linspace(0, n - 2, 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, im = cap.read()
        if not ok: continue
        g = cv2.cvtColor(cv2.resize(im, (960, int(960 * im.shape[0] / im.shape[1]))), cv2.COLOR_BGR2GRAY)
        sharp.append(cv2.Laplacian(g, cv2.CV_64F).var())
        t = cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1])))
        tiles.append(cv2.putText(t, f"{k / fps:.0f}s", (8, 28), 0, 0.8, (0, 255, 255), 2))
    shown = f"{tiles[0].shape[1]}x{tiles[0].shape[0]}" if tiles else "-"
    print(f"{os.path.basename(path)}: {w}x{h} (decoded {shown} tiles) {fourcc} {fps:.1f} fps, {n} frames = {n / max(fps, 1):.0f} s, "
          f"sharpness median {np.median(sharp) if sharp else 0:.0f}")
    if tiles:
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
        cv2.imwrite(os.path.join(out, os.path.splitext(os.path.basename(path))[0] + "_sheet.jpg"), np.vstack(rows))
