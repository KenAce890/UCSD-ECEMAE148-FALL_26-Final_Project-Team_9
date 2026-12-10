# Track 2 Gaussian splat (outdoor courtyard, night)

Built 2026-12-03 from `Downloads\track2_20261203.tar` (`splat_runs/run_20261203_181907`): 1966 frames, OAK-D Pro W RGB socket 0.
The tar's Donkeycar tub (`data/tub_8_26-12-03`) was not used, because its images are too small for splatting.

## Files
| File | What |
|---|---|
| `track_splat_metric.ply` | The splat (475k Gaussians, SH degree 3), standard 3DGS PLY. **Units are meters.** |
| `world_frame.json` | World-frame definition: scale 1.632 m per COLMAP unit (depth rel.MAD 9.4%), camera height 0.269 m. |
| `camera_pinhole.json` | Undistorted pinhole camera: 1280x800, fx=fy=476.94, cx=639.5, cy=399.5. Same camera as track 1. |
| `transforms.json` | All 1966 camera poses in the world frame (nerfstudio format, OpenGL axes, c2w). |
| `eval.json` | Held-out frames (every 10th): PSNR 24.0, SSIM 0.66, LPIPS 0.52. |
| `render_check_real_vs_splat.jpg` | Real photo (left) vs. PLY render (right) at held-out poses. |

World frame, as in track 1: **+z up, floor z = 0, meters**. The driven path spans about 19.8 x 5.5 m and is planar to 2.4 cm rms.

## Viewing
In Ubuntu: `conda activate splat && python /mnt/c/Users/cngam/track2_splat_model/scripts/view_ply.py /mnt/c/Users/cngam/track2_splat_model/track_splat_metric.ply /mnt/c/Users/cngam/track2_splat_model/transforms.json`
then open http://localhost:8080 in Windows. Drag to orbit, right-drag to pan, scroll to zoom, WASD/QE to fly. The "car pose" slider jumps to a captured frame.

## Known limits
- Buildings, lights and the far scene are sharp. **The near ground is smeared, and some lane dashes are missing.** The camera is 27 cm up, so the ground is seen at grazing angles, and the night images are noisy (ISO 1600).
- People were masked out of training (small, distant).

## Rebuilding
Same order as `scripts/README.txt`. The scripts take env vars `T` (working dir, default ~/splat/track2), `EXP` (default track2) and `W` (Windows output dir).
COLMAP put all frames in `colmap/sparse/1` (`sparse/0` was a 2-image stub), so pass the full model to `align.py`.
`train_track.sh` runs ns-train through `ns_train_nopin.py` with a uint8 image cache. Otherwise WSL (15 GB) OOM-kills training at this frame count.
