# Track Gaussian splat

Built 2026-12-03 from `Downloads\track_splat.tar`: 962 frames from 2 runs, OAK-D Pro W RGB socket 0.

## Files
| File | What |
|---|---|
| `track_splat_metric.ply` | The splat (1.35M Gaussians, SH degree 3), standard 3DGS PLY layout. **Units are meters.** |
| `world_frame.json` | World-frame definition and how it was derived (scale, camera height, fit quality). |
| `camera_pinhole.json` | Intrinsics of the undistorted pinhole camera the splat was trained with, plus the original OAK-D K and distortion. |
| `transforms.json` | All 962 camera poses in the world frame (nerfstudio format, OpenGL camera axes, c2w). |
| `eval.json` | nerfstudio metrics on held-out frames (every 10th): PSNR 23.5, SSIM 0.72, LPIPS 0.29 (people included). |

## World frame
- **+z up, floor at z = 0, meters.** Origin is on the floor under the centroid of the driven path; x is along the path's longest direction.
- Scale comes from the OAK-D depth maps (0.402 m per COLMAP unit; the median per-point disagreement is 7%, so overall scale is good to a few percent).
- Camera height above the floor: **0.273 m**. The driven path is planar to within 0.4 cm, and the camera is level (0.1° tilt).
- Driven area: about 3.3 x 3.3 m. Gaussians farther out are walls and the background; some sit below z=0, which is normal for reflections on a glossy floor.

## Rendering the car's view (e.g. in a gym env)
Use the pinhole camera from `camera_pinhole.json`: 1280x800, fx=fy=476.94, cx=639.5, cy=399.5 (106.6° HFOV).
For a camera at (x, y) on the track with heading `yaw` (radians, about +z):
- position `[x, y, 0.273]`
- OpenCV camera axes: forward = `[cos yaw, sin yaw, 0]`, right = `[sin yaw, -cos yaw, 0]`, down = `[0, 0, -1]`
- `c2w[:3,:3] = column_stack([right, down, forward])`, `viewmat = inv(c2w)` → `gsplat.rasterization(..., viewmats=viewmat[None], Ks=K[None], width=1280, height=800, sh_degree=3)`

`scripts/render_check.py` is a working example: it loads this PLY with plain gsplat and renders the held-out poses (mean PSNR 25.6 dB vs. real photos, people excluded).
To match the real camera's look exactly, re-apply the OAK-D distortion (`orig_K`, `orig_D` in `camera_pinhole.json`) with `cv2.initUndistortRectifyMap` in reverse, or train the policy on undistorted images on the car too.

## Known limits
- People were masked out of training. Where someone sat in many frames, the area behind them is a blurry patch.
- Fine detail very close to the camera (couch edges, chair legs at <0.5 m) is softer than the track and floor.

## Viewing / rebuilding
- Interactive viewer (in Ubuntu): `conda activate splat && ns-viewer --load-config ~/splat/outputs/track/splatfacto/v1/config.yml`, then open the printed localhost URL in your Windows browser.
- Pipeline: `scripts/` holds undistort → person masks → COLMAP → metric alignment → train → export/convert. See the order in `scripts/README.txt`.
