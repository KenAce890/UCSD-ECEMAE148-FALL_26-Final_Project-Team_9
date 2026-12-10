"""Split a DonkeyCar tub into one tub per recording session (each run of `manage.py drive`).

The source tub is only read, never changed. Images are copied as-is (no re-encoding), and
records are renumbered from 0 in each new tub. Deleted records are left out.

Each new tub is named <prefix>_<track>_<n>, where <track> is guessed from the session's first
recorded position (pos/pos_x, pos/pos_z), matched to the nearest start point among the
<sdsim>/Assets/Resources/Track/*_info.json files.

usage (in the donkey env):
  python split_tub.py C:\\Users\\cngam\\mycar_sim\\data  [--out C:\\Users\\cngam\\mycar_sim\\tubs]
"""
import argparse, glob, json, math, os, shutil, sys
from donkeycar.parts.tub_v2 import Tub

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRACKS = os.path.join(HERE, "..", "..", "sdsim", "Assets", "Resources", "Track")

ap = argparse.ArgumentParser()
ap.add_argument("tub")
ap.add_argument("--out", help="folder for the new tubs (default: next to the source tub, in 'tubs')")
ap.add_argument("--prefix", default="tub")
ap.add_argument("--tracks", default=DEFAULT_TRACKS, help="folder with <track>_info.json files")
a = ap.parse_args()

src = os.path.abspath(a.tub)
out = os.path.abspath(a.out or os.path.join(os.path.dirname(src), "tubs"))
lines = open(os.path.join(src, "manifest.json"), encoding="utf-8").read().splitlines()
inputs, types = json.loads(lines[0]), json.loads(lines[1])
meta = json.loads(lines[4])
deleted = set(meta.get("deleted_indexes", []))
img_keys = [k for k, t in zip(inputs, types) if t in ("image_array", "gray16_array")]

# start points of the known tracks, in the meters that pos/pos_x,z are recorded in
starts = {}
for f in glob.glob(os.path.join(a.tracks, "*_info.json")):
    i = json.load(open(f))
    k = i.get("worldScale", 1.0) or 1.0
    starts[i["name"]] = (i["startPos"][0] / k, i["startPos"][2] / k)

sessions = {}
for c in meta["paths"]:
    for line in open(os.path.join(src, c), encoding="utf-8"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue        # a half-written last line while DonkeyCar is still recording
        if r["_index"] in deleted:
            continue
        sessions.setdefault(r["_session_id"], []).append(r)

def track_of(rec):
    if not starts or "pos/pos_x" not in rec:
        return "unknown"
    p = (rec["pos/pos_x"], rec["pos/pos_z"])
    name, d = min(((n, math.dist(p, s)) for n, s in starts.items()), key=lambda t: t[1])
    return name if d < 1.0 else "unknown"

os.makedirs(out, exist_ok=True)
count = {}
for sid in sorted(sessions, key=lambda s: sessions[s][0]["_index"]):
    recs = sessions[sid]
    track = track_of(recs[0])
    count[track] = count.get(track, 0) + 1
    dst = os.path.join(out, f"{a.prefix}_{track}_{count[track]}")
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists; remove it or pass a different --out")
    tub = Tub(dst, inputs=inputs, types=types)
    missing = 0
    for r in recs:
        if any(k in r and not os.path.exists(os.path.join(src, "images", r[k])) for k in img_keys):
            missing += 1        # record whose image file is gone: leave it out
            continue
        new = dict(r)
        idx = tub.manifest.current_index
        new["_index"] = idx
        for k in img_keys:
            if k in r:
                name = f"{idx}_{k.replace('/', '_')}_{os.path.splitext(r[k])[1] or '.jpg'}"
                shutil.copy2(os.path.join(src, "images", r[k]), os.path.join(dst, "images", name))
                new[k] = name
        tub.manifest.write_record(new)
    tub.close()
    note = f" (skipped {missing} with no image file)" if missing else ""
    print(f"{sid}: {len(recs) - missing:6d} records, track {track:10s} -> {dst}{note}")
