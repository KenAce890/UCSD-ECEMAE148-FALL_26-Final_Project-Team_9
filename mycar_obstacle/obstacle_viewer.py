"""
Live obstacle view in a window, on your laptop, while the car drives.

Shows what the car's obstacle code sees, live from the car (manage.py drive with OBSTACLE_AVOID = True):
  left:   color camera view with see-through masks (orange = obstacle, red = person; track: gray,
          green with the ROS 2 car stack, which also labels each mask with its class and score), boxes,
          distance from the front bumper (m and inches), red box = in the car's path,
          green ticks = the car's path width 1 m and 2 m ahead, the car's decision at the top
  right:  stereo depth (warm = near, cool = far, black = no depth)
  bottom: the nearest objects in the path in big numbers, the car's decision, model fps

It only watches: the car keeps driving the same with or without it, and it reconnects by itself
when the car (re)starts.

usage (on your laptop; needs: pip install opencv-python numpy):
    python obstacle_viewer.py                  # car at 100.117.204.168
    python obstacle_viewer.py 192.168.1.50     # another address
    python obstacle_viewer.py --scale 1.5
keys:  q / Esc quit   s snapshot   r start/stop recording a video   + / - size
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from datetime import datetime

import cv2
import numpy as np

ap = argparse.ArgumentParser(description="Live obstacle view from the car")
ap.add_argument("host", nargs="?", default="100.117.204.168", help="car address (default 100.117.204.168)")
ap.add_argument("--port", type=int, default=8890, help="OBSTACLE_STREAM_PORT in myconfig.py (default 8890)")
ap.add_argument("--scale", type=float, default=2.0, help="window size (default 2x)")
ap.add_argument("--out", default="viewer_captures", help="folder for snapshots and videos")
args = ap.parse_args()
BASE = f"http://{args.host}:{args.port}"

latest = {"img": None, "img_t": 0.0, "info": None, "frames": 0, "error": "connecting..."}
lock = threading.Lock()


def read_video():
    """Reads the car's MJPEG stream; keeps only the newest frame; reconnects when the car restarts."""
    while True:
        try:
            with urllib.request.urlopen(BASE + "/", timeout=5) as r:
                with lock:
                    latest["error"] = None
                while True:
                    line = r.readline()
                    if not line:
                        raise ConnectionError("stream ended")
                    if line.lower().startswith(b"content-length:"):
                        n = int(line.split(b":")[1])
                        while r.readline() not in (b"\r\n", b"\n"):
                            pass
                        img = cv2.imdecode(np.frombuffer(r.read(n), np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            with lock:
                                latest["img"], latest["img_t"] = img, time.time()
                                latest["frames"] += 1
        except Exception as e:
            with lock:
                latest["error"] = f"waiting for the car at {BASE}  ({type(e).__name__})"
            time.sleep(1.0)


def read_numbers():
    """Polls the car's /dets numbers (distances, decision, model fps) 10 times a second."""
    while True:
        try:
            with urllib.request.urlopen(BASE + "/dets", timeout=2) as r:
                info = json.loads(r.read() or b"{}")
            with lock:
                latest["info"] = info
            time.sleep(0.1)
        except Exception:
            time.sleep(1.0)


def text(img, s, org, size, col, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, size, col, thick, cv2.LINE_AA)


def state_color(state):
    if not state or state.startswith("clear"):
        return (90, 220, 90)
    if state.startswith(("STOP", "back", "wait")):
        return (60, 60, 255)
    return (0, 180, 255)


def panel(width, info, view_fps, age, recording):
    h = 150
    p = np.full((h, width, 3), 28, np.uint8)
    info = info or {}
    state = info.get("state") or "clear"
    text(p, state, (14, 38), 0.9, state_color(state), 2)
    dets = info.get("dets", [])
    in_path = sorted([d for d in dets if d["in_path"] and d["bumper_m"] is not None], key=lambda d: d["bumper_m"])
    others = sorted([d for d in dets if not d["in_path"] and d["bumper_m"] is not None], key=lambda d: d["bumper_m"])
    if in_path:
        d = in_path[0]
        m = d["bumper_m"]
        col = (60, 60, 255) if (m <= 0.155 or (d["label"] == "person" and m <= 0.305)) else (0, 180, 255) if m <= 0.76 else (230, 230, 230)
        text(p, f"IN PATH: {d['label']}  {m:.2f} m  ({m / 0.3048:.1f} ft, {m / 0.0254:.0f} in)", (14, 82), 0.85, col, 2)
        if len(in_path) > 1:
            text(p, "also in path: " + ",  ".join(f"{x['label']} {x['bumper_m']:.2f} m" for x in in_path[1:4]), (14, 112), 0.55, (220, 220, 220))
    else:
        text(p, "path clear", (14, 82), 0.85, (90, 220, 90), 2)
    if others:
        text(p, "beside the path: " + ",  ".join(f"{x['label']} {x['bumper_m']:.2f} m" for x in others[:4]), (14, 138), 0.5, (170, 170, 170))
    right = width - 300
    text(p, f"model {info.get('model_fps', 0):.1f} fps", (right, 34), 0.6, (230, 230, 230))
    text(p, f"view  {view_fps:.1f} fps", (right, 60), 0.6, (230, 230, 230))
    stale = age > 1.0
    text(p, f"frame age {age:.1f} s" + ("  (STALE)" if stale else ""), (right, 86), 0.6, (60, 60, 255) if stale else (230, 230, 230))
    text(p, "q quit  s snapshot  r record  +/- size", (right, 138), 0.45, (150, 150, 150))
    if recording:
        cv2.circle(p, (right + 8, 108), 7, (0, 0, 255), -1)
        text(p, "REC", (right + 22, 114), 0.6, (60, 60, 255), 2)
    return p


def main():
    threading.Thread(target=read_video, daemon=True).start()
    threading.Thread(target=read_numbers, daemon=True).start()
    os.makedirs(args.out, exist_ok=True)
    win = "Car obstacle view"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    scale, writer, rec_path = args.scale, None, None
    fps, last_frames, last_t = 0.0, 0, time.time()
    while True:
        with lock:
            img, img_t, info, frames, err = latest["img"], latest["img_t"], latest["info"], latest["frames"], latest["error"]
        now = time.time()
        if now - last_t >= 1.0:
            fps, last_frames, last_t = (frames - last_frames) / (now - last_t), frames, now
        if img is None:
            screen = np.full((int(256 * scale), int(832 * scale), 3), 20, np.uint8)
            text(screen, err or "waiting for the first frame...", (20, 50), 0.8, (230, 230, 230), 2)
            text(screen, "start the car:  python manage.py drive   (OBSTACLE_AVOID = True)", (20, 95), 0.6, (170, 170, 170))
        else:
            big = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_LINEAR)
            screen = np.vstack([big, panel(big.shape[1], info, fps, now - img_t, writer is not None)])
            if err:
                text(screen, "connection lost - " + err, (20, 40), 0.7, (60, 60, 255), 2)
        cv2.imshow(win, screen)
        if writer is not None and img is not None:
            if (screen.shape[1], screen.shape[0]) != writer_size:
                writer.release(); writer = None
                print(f"recording stopped (window size changed): {rec_path}")
            else:
                writer.write(screen)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("s"):
            pth = os.path.join(args.out, datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(pth, screen); print("saved", pth)
        elif k == ord("r"):
            if writer is None:
                rec_path = os.path.join(args.out, datetime.now().strftime("rec_%Y%m%d_%H%M%S.mp4"))
                writer_size = (screen.shape[1], screen.shape[0])
                writer = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, writer_size)
                print("recording", rec_path)
            else:
                writer.release(); writer = None; print("saved", rec_path)
        elif k in (ord("+"), ord("=")):
            scale = min(4.0, scale + 0.25)
        elif k in (ord("-"), ord("_")):
            scale = max(0.75, scale - 0.25)
    if writer is not None:
        writer.release(); print("saved", rec_path)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
