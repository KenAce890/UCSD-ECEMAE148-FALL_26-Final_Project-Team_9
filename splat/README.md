# Gaussian splats of the track

These scripts turn the car's camera frames, a ROS 2 bag or a phone video into a **metric** Gaussian splat of the
track: meters, +z up, floor at z = 0. The same `.ply` files feed both simulators:
- Isaac Sim (`../ros2/pc/isaac/`, through `../ros2/pc/isaac/tools/convert_ply.py`)
- the Unity game / DonkeyCar sim (`../unity/`)

Everything runs in WSL2 Ubuntu with conda env `splat` (nerfstudio, gsplat, COLMAP 3.11, CUDA 12.8).
`splat-setup.sh` installs it on an RTX 50-series card. It also covers the Ubuntu 26.04 GCC and glibc fixes.

## Tracks

`tracks/<name>/` keeps each model's README (exact commands, results), `world_frame.json` (COLMAP → meters),
`camera_pinhole.json`, `eval.json` and a real-vs-splat check picture. The `.ply` files are not in git (see
`../SIMULATION.md`).

| Track | Source | Held-out PSNR | Used by |
|---|---|---|---|
| `track` | first track capture (OAK frames, tar) | see its README | first tests |
| `track2` | courtyard at night, OAK frames | 24.0 | Unity `track2` scene |
| `dataset1` | ROS 2 MCAP bag in a tar (15 min, 2,529 keyframes) | 25.4 | Unity `dataset1` scene, Isaac `sim_scene_swept.usda` |
| `track_combo` | dataset1 + phone walk-through IMG_5932, tone-matched | 25.2 on the car's views; much cleaner floor off the line | Isaac default `sim_scene_combo.usda` |

## Pipeline (`scripts/`)

| Step | Script | What it does |
|---|---|---|
| 0 | `probe_bag.py`, `bagio.py` | shows what a bag holds; reads MCAP straight out of a `.tar` |
| 1 | `extract_frames.py` | keeps the sharpest frame every 12 cm or 5° of travel, with aligned depth |
| 2 | `undistort.py` | OAK calibration → pinhole images + `pinhole.json` |
| 3 | `masks.py` | Mask R-CNN person masks (for nerfstudio and for COLMAP) |
| 4 | `colmap_run.sh` | GPU features, sequential + loop matching, mapper |
| 5 | `align.py` | metric scale from stereo depth, floor plane → +z up, z = 0 → `transforms.json`, `world_frame.json` |
| 6 | `train_track.sh` (`ns_train_nopin.py`) | splatfacto 30k steps (~16-20 min on a 5070 Ti), without pinned memory so WSL doesn't run out |
| 7 | `finish.sh` (`to_metric.py`, `render_check.py`) | export, convert to meters, ns-eval, real-vs-splat picture |
| view | `view_ply.py`, `view_ns.sh` | browser viewer at http://localhost:8080 |
| misc | `train_status.sh`, `pack_for_t7.sh`, `run_ours_compare.sh`, `plyio.py` | progress, tar to the T7, team gsplat trainer comparison, PLY I/O |

Each model README lists the exact arguments. The scripts have the PC's paths in them (`~/splat/...`,
`/mnt/c/Users/cngam/...`): change them for another machine.

## Mixing a phone video

A phone walk-through fills in the floor and the sides the car's camera never saw. Scripts:
`../ros2/pc/isaac/tools/track_combo_prep.sh`, `track_combo_train.sh` and `combo_align.py`.
1. Register the phone frames into the car model's COLMAP model, so the metric frame stays the same.
2. **Tone-match the phone frames to the car camera** (`scripts/tonematch.py`): per-channel histogram matching on
   the floor half of the images. At night the phone was 2.3x brighter than the OAK, and without this the splat's
   floor came out phone-bright wherever only the phone saw it.
3. Keep **intrinsics per frame** in `transforms.json`. nerfstudio applies top-level `fl_x`/`w`/`h` to every frame.

## Objects (obstacles)

`../ros2/pc/isaac/tools/object_prep.sh` → `object_train.sh` → `crop_object.py` turns a phone walk-around of one
object into a cut-out, upright splat at its measured size: cones 9 in tall with a 6x6 in base, chairs 30 in
tall, the robocar 19 x 11 in.

## Limits

- The splat looks right only near where the camera went: about ±0.7 m from the driven line.
- The near floor has brush-stroke streaks, because the camera is 25 cm up and sees it at grazing angles.
- Lighting is fixed to the capture.
- Wheel odometry reads about 15% short against the depth scale (dataset1 README).
