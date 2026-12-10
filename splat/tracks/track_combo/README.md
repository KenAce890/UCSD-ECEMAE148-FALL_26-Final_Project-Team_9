# track_combo: dataset1 + phone walk-through (2026-12-08)

dataset1 (the car's own OAK frames) retrained together with the phone video `IMG_5932.MOV` (T7 `/mnt/t7/robocar/`,
112 s, 1080p, a night walk around the whole track loop).

- 307 of the video's 450 frames were registered into dataset1's COLMAP model, so the metric world frame is kept
  (`../../../ros2/pc/isaac/tools/track_combo_prep.sh`, `combo_align.py`).
- The phone frames are about 2.3x brighter than the OAK's at night (floor V 140 vs 62). Before training, they are
  tone-matched to the OAK: per-channel CDF matching on the lower half of the images (`../../scripts/tonematch.py`,
  output `~/splat/track_combo_tm`).
- `transforms.json` keeps intrinsics per frame. With top-level `fl_x`/`w`/`h`, nerfstudio would use one camera
  for every frame.
- Result (`eval.json`, `render_check_real_vs_splat.jpg`): PSNR 25.2 on the car's held-out views (dataset1 alone:
  25.4). Floor V is 61.5 (real 63.5). Off the car's line (U-turn exit, planter edges) the floor is clean where
  dataset1 smears it.
- PC files: `C:\Users\cngam\track_combo_splat_model\tonematched\track_splat_metric.ply` (52 MB) and
  `track_splat_metric_swept.ply` (floaters removed). In Isaac: `track_combo_splat_swept.usdc`,
  `track_scene_combo.usda`, `sim_scene_combo.usda` (the default scene).
