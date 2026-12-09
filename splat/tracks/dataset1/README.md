# dataset1 Gaussian splat (outdoor courtyard, night, 2026-12-07)

Built from `Downloads\dataset1_20261207_055702.tar`, a ROS 2 MCAP bag recorded on the car: 15 min, 326 m of driving.
2,529 keyframes come from `/oak/rgb/image_raw` (640x400). Depth is `/oak/stereo/image_raw` (16UC1 mm, aligned to RGB), and the calibration is `/oak/rgb/camera_info`.
It is the same courtyard as track2, driven as repeated laps.

## Files
| File | What |
|---|---|
| `track_splat_metric.ply` | The splat (271,605 Gaussians, SH degree 3), standard 3DGS PLY. **Units are meters.** |
| `world_frame.json` | World frame: scale 1.648 m per COLMAP unit (depth rel.MAD 10.5%), camera height 0.255 m. |
| `camera_pinhole.json` | Undistorted pinhole camera: 640x400, fx=fy=238.17, cx=319.5, cy=199.5 (HFOV 107 deg). |
| `transforms.json` | All 2,529 camera poses in the world frame (nerfstudio format, OpenGL axes, c2w). |
| `eval.json` | Held-out frames (every 10th): **PSNR 25.4, SSIM 0.72, LPIPS 0.35**. The independent PLY render check also gives 25.4 dB. |
| `render_check_real_vs_splat.jpg` | Real photo (left) vs. PLY render (right) at held-out poses. |
| `contact_sheet.jpg`, `undistort_preview.jpg` | 16 keyframes across the run; raw vs. undistorted frames. |

World frame, as in track1/track2: **+z up, floor z = 0, meters**. The driven path spans 18.7 x 5.0 m and is planar to 2.3 cm rms.

## Viewing
In Ubuntu: `conda activate splat && python /mnt/c/Users/cngam/dataset1_splat_model/scripts/view_ply.py /mnt/c/Users/cngam/dataset1_splat_model/track_splat_metric.ply /mnt/c/Users/cngam/dataset1_splat_model/transforms.json`
then open http://localhost:8080 in Windows.

## Compared with track2
This one is better: PSNR 25.4 vs 24.0, and LPIPS 0.35 vs 0.52. The lane dashes and edge lines are now present.
The near ground still has brush-stroke streaks, because the camera sits 25 cm up and sees it at grazing angles.

## Scale vs. wheel odometry
The depth-based scale makes the camera path **17% longer than `/odometry/filtered`** reports (389 vs 326 m). The ratio holds on straight segments (1.168), and total turning agrees within 4%.
The depth scale is consistent with the static transform: `base_link -> oak` z = 0.237 m plus a 0.255 m camera height puts base_link 2 cm above the ground. The odometry scale would put base_link below the ground.
**The car's wheel odometry probably under-reports distance by about 15%.** The VESC speed-to-ERPM gain is worth checking.

## Rebuilding (WSL, `conda activate splat`)
1. `~/splat/bagenv/bin/python scripts/extract_frames.py TAR ~/splat/data/dataset1` keeps the sharpest frame every 12 cm or 5 deg, with depth (`bagenv` is a separate venv with mcap + rosbags). It reads the bag inside the tar directly, so there is no need to extract the 35 GB.
2. `python scripts/undistort.py ~/splat/data/dataset1 ~/splat/dataset1`, then `python scripts/masks.py ~/splat/dataset1` (people were found in 999 frames, mean 1% of the area).
3. `bash scripts/colmap_run.sh`: all 2,529 frames registered into `sparse/0`, 115k points, 0.80 px. The mapper takes about 2 h.
4. `python scripts/align.py ~/splat/dataset1 ~/splat/data/dataset1 ~/splat/dataset1/colmap/sparse/0`
5. `bash scripts/train_track.sh` (about 20 min), then `bash scripts/finish.sh`. The scripts take env `T`/`EXP`/`W`; the defaults point here.

Memory: training needs about 6 GB in WSL. If Windows runs low, drop WSL's file cache first (`wsl -u root -- sh -c "echo 1 > /proc/sys/vm/drop_caches"`).
