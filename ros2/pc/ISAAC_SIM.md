# Isaac Sim closed loop (PC)

The robocar26 stack (obstacle node, EKF, costmap, planner, mux, gate) driving a simulated car around the
courtyard track in Isaac Sim 6.2 on the PC. The scene is a Gaussian splat of the real courtyard (dataset1 bag
+ phone video), with splat obstacles (cones, chairs) cut from phone videos and scaled to their measured size.

**The real car is the ground truth.** `car.yaml`, `robot.yaml` (camera mount) and the 2026-12-08 bags define the
sim car; the sim is never tuned to make the planner look good. Only `navigation.yaml` is tuned here, and only
after the sim reproduces the real problem. Nothing tuned here goes to the car without a track test.

**Domain 42.** The sim uses `ROS_DOMAIN_ID=42` (`sim_env.sh`, `robocar_isaac.py --domain`). 26 is the car's: on
the same network the car would take the sim's camera and drive commands. Both scripts refuse 26 unless asked.

## Layout

| Where | What |
|---|---|
| Windows | Isaac Sim 6.2.0 standalone (`C:\isaacsim`), runs `isaac/robocar_isaac.py` with its own Python (Jazzy rclpy from `isaacsim.ros2.bridge`) |
| WSL Ubuntu 24.04 | ROS 2 Jazzy, `~/sim_ws` (symlinks to the robocar26 packages + `ackermann_mux` from source, f1tenth `foxy-devel`), `isaac/sim_stack.launch.py`, `nn_sim.py` |
| `.wslconfig` | `networkingMode=mirrored`: in NAT mode the Windows firewall drops WSL -> Windows UDP |
| Middleware | **rmw_zenoh_cpp** for the sim (not the car's Fast DDS), router in WSL on 127.0.0.1:7447 only, multicast scouting off: nothing leaves the PC. WSL: `sudo apt install ros-jazzy-rmw-zenoh-cpp` |
| Clock | WSL follows the Windows clock through chrony on `/dev/ptp_hyperv` (`/etc/chrony/conf.d/hyperv.conf`); without it WSL ran ~0.5-1 s behind, and Isaac stamps every message with Windows time |

| File | Role |
|---|---|
| `isaac/robocar_isaac.py` | the car: kinematic bicycle at 200 Hz, OAK-D Pro W camera (RGB + stereo depth), IMU, VESC-style `/odom`, `/sim/ground_truth` |
| `isaac/sim_stack.launch.py` | the car's nodes with the car's configs: mux, gate, ekf_inputs + EKF, obstacle node, costmap, planner, `nn_sim.py` |
| `nn_sim.py` | the OAK's model on the PC: same ONNX as the blob (`robocar26_yolo11n_seg_256x416`), publishes `/oak/nn/detections`, `/oak/nn/instances` like the OAK |
| `isaac/run_laps.py` | holds `/autonomy/enable`, records a bag, counts laps / off-track / reversals from the true pose |
| `isaac/tools/bag_metrics.py` | the same metrics for real bags and sim bags (reversals/min, full lock %, tight-turn steer/speed, min radius) |
| `isaac/tools/fit_dynamics.py` | fits servo dead time / slew and speed lag from real AUTO bags |
| `isaac/run_setting.sh` | one experiment: Isaac + stack with a given navigation.yaml, N laps, metrics, into `~/sim_runs/LABEL` |
| `isaac/people.py` | animated people crossing the track (`--people s[:side[:speed[:wait]]] ...`) |
| `isaac/synth.py` | synthetic training frames with exact obstacle / person labels (`--synth N`) |
| `isaac/tools/make_yolo_labels.py` | YOLO-seg dataset from synth frames + real OAK frames (the current model as teacher) |
| `isaac/wait_topic.py` | waits for `/sim/status` (run_setting.sh); `ros2 topic echo` matched Isaac's topics but received nothing across the two Zenoh versions |
| `isaac/terrain_dataset1.npz`, `isaac/tools/terrain_from_poses.py` | ground planes (10 cm grid) from the real car's 2,529 dataset1 poses; the sim car follows them (height, pitch, roll) |
| `isaac/depth_support.py` | drops splat depth points not supported down to the floor (alpha-depth phantoms) |
| `isaac/track_dataset1_lines.npz` | dash centerline, per-point half width, dash and white line points from the real frames (off-track reference) |
| `isaac/tools/summarize_runs.py` | one table row per run (laps, reversals per lap, U-turn reversals, off-track, planner events) |
| `isaac/tools/run_video.py` | camera / costmap / planner video of a run (needs `--save-frames`) |
| `isaac/tools/filter_swept.py`, `convert_ply.py` | removes floaters in the recording car's swept volume; PLY -> USD |
| `isaac/tools/linecheck/` | line finder on real vs sim frames at the same poses, night calibration, track width and line map |
| `isaac/courtyard_align.json` | `tests/courtyard.npz` -> splat world (ICP on the track lines, median 0.19 m) |
| `isaac/usd/*.usda` | the scenes (`sim_scene_combo.usda` default); they sublayer the splat `.usdc` files, which are too big for git (see `../../SIMULATION.md`) and must sit next to them |
| `isaac/tools/build_track_scene.py` | track splat PLY -> `track_scene.usda` (splat + physics scene + floor collider), with an Isaac-vs-real render check |
| `isaac/tools/object_prep.sh`, `object_train.sh`, `video_frames.py`, `prep_all.sh`, `run_all.sh` | one phone walk-around video per object -> frames, masks, COLMAP -> splatfacto splat |
| `isaac/tools/crop_object.py`, `add_objects.py` | cut the object out, stand it up, scale it to its measured size; put the objects on the track with box colliders (`--set mixed` / `scenery`) |
| `isaac/tools/track_combo_*.sh`, `combo_align.py` | add the phone walk-through (IMG_5932) to dataset1's model in its metric frame (tone-matching: `../../splat/scripts/tonematch.py`) |
| `isaac/tools/open_scene.py`, `cone_diag.py`, `bag_peek.py`, `probe_videos.py`, `tools/debug/` | open a scene in the GUI; one-off checks |
| `isaac/setup/ros2_jazzy_setup.sh`, `ros2_ws_setup.sh` | ROS 2 Jazzy + `~/sim_ws` in the Ubuntu 24.04 WSL distro |
| `../models/robocar26_yolo11n_seg_256x416.onnx` | the obstacle model for `nn_sim.py` |

## Running

```bash
# WSL (Ubuntu 24.04)
source ~/team9/ros2/pc/sim_env.sh                      # Jazzy + sim_ws, domain 42, rmw_zenoh_cpp
ZENOH_CONFIG_OVERRIDE="$ZENOH_ROUTER_CONFIG_OVERRIDE" ros2 run rmw_zenoh_cpp rmw_zenohd &   # the router (run_setting.sh starts it)
ros2 launch ~/team9/ros2/pc/isaac/sim_stack.launch.py  [nav_params:=/path/to/navigation.yaml]
# Windows PowerShell
C:\isaacsim\python.bat \\wsl.localhost\Ubuntu-24.04\home\cngamer\team9\ros2\pc\isaac\robocar_isaac.py --headless --start-s 12
#   default scene: sim_scene_combo.usda (dataset1 + phone video, floaters removed; the night results below used sim_scene_swept.usda)
#   night: --night-contrast 0.6 --night-noise 5 (12-08 evening); frames for a video: --save-frames DIR --save-every 4
# WSL, second shell
python3 ~/team9/ros2/pc/isaac/run_laps.py --laps 5 --out ~/sim_runs/<label>
python3 ~/team9/ros2/pc/isaac/tools/bag_metrics.py ~/sim_runs/<label> ~/sim_runs/<label>/bag
```

## Scene

- Track (default `sim_scene_combo.usda`): the dataset1 splat (the car's own OAK frames, metric) retrained with
  the phone walk-through IMG_5932 (T7): 307 video frames registered into dataset1's COLMAP model, so the metric
  frame is kept. The phone exposes ~2.3x brighter than the OAK at night (floor V 140 vs 62), and the splat took
  that brightness where only the phone saw the floor; the phone frames are tone-matched to the OAK first
  (per-channel histogram matching on the floor half of the images). Result: on the car's own held-out views
  PSNR 25.2 (dataset1 alone 25.4), floor V 61.5 (real 63.5, dataset1 61.0); off the car's line (U-turn exit,
  planter edges) the floor is clean where dataset1 smears it (`C:\Users\cngam\isaac_assets\check\combo_vs_dataset1_tm.jpg`).
  Floaters in the recording car's swept volume removed as for dataset1. `sim_scene_swept.usda` = dataset1 only.
- Obstacles: splats of the real cones (red, yellow, blue: 9 in tall, 6x6 in base) and chairs (green, orange:
  30 in tall), each cut from a phone walk-around, stood upright on its support plane and scaled to the measured
  height; invisible box colliders (cones get the real 6x6 in base, which the crop loses). `add_objects.py --set`
  puts them on the track (`mixed`: 4 cones + 2 chairs) or beside it (`scenery`).
- People (`--people`): Isaac Sim 6.2 People characters (textured) walk back and forth across the track at the
  given points and wait off the track. Their Reallusion rigs only animate through Isaac's animation graph,
  whose pose never reached the render in the headless camera loop; so Isaac's biped walk / idle clips are
  retargeted offline onto the rigs (`tools/retarget_bake.py`, rotations relative to the T-pose per mapped joint)
  and bound directly. The model labels them person (0.45-0.58 from 3-4 m). The grey `biped_demo` mannequin
  (`--people-style biped`) is labelled obstacle or nothing: not useful for person tests.
- Assets: `tools/get_people.sh` (Isaac asset server), then `tools/retarget_bake.py` in Isaac's python.

## Sim car vs the real car

| | Real car | Sim | Source |
|---|---|---|---|
| Wheelbase | 0.26 m | 0.26 m | car.yaml |
| Steering limit | 0.300 rad (left), servo end stop -0.318 right | same | car.yaml max_steer, trim 0.494, gain -1.29 |
| Full-lock radius | 0.84 m (tape) | 0.84 m | L / tan(0.300) = 0.84; the 2026-12-08 bags give **0.83 m** from gyro yaw rate and wheel speed (yaw = 1.017 x v tan(delta)/L) |
| Servo | 0.10 s dead time, 1.5 rad/s slew | same | `fit_dynamics.py` on the 4 AUTO bags (rms 0.07 rad/s yaw rate) |
| Speed response | first-order lag 0.30 s | same | `fit_dynamics.py` (rms 0.07 m/s) |
| Stall | commands below ~0.2 m/s stall (51% of 0.1-0.2 m/s commands, 1-3% above) | |cmd| < 0.2 m/s -> 0 | bags |
| Speed cap | 0.4 m/s (gate) | real gate with car.yaml | car.yaml |
| Camera | OAK-D Pro W, 0.237 m high, pitch 0.044 rad, 640x400 | same mount; render 1600x1000 pinhole, warped on the GPU with the real rational-model distortion (K, D from the dataset1 bag) | robot.yaml, camera_info |
| Camera FOV | 127 x 79.5 deg (spec) | 128.5 x 80.6 deg | lens model |
| Stereo depth | OAK stereo, mm, 640x400, aligned to RGB as a **pinhole image with the RGB K** (no distortion); HIGH_DENSITY preset (7x7 median) | splat depth resampled to the K pinhole; floor pixels = exact ground-plane depth; 7x7 median; correlated stereo noise | oak_node.py; dataset1 depth frames (see Findings) |
| Ground | the scanned courtyard: height p5..p95 -2.5..+4.5 cm, pitch -0.8..+1.6 deg, roll -2.8..+2.0 deg under the car | the car follows the same ground (`terrain_dataset1.npz`); IMU sees gravity through the tilt | dataset1 poses |
| Odometry | VESC: speed from ERPM, yaw rate from the servo command | same (from the commanded steering, like `vesc_to_odom`) | |
| IMU | BMI270 in oak_imu_frame, gravity + gyro | same, pitched with the camera | |
| Model | blob on the OAK (6 shaves) | the same network as ONNX on the PC, ~17 fps | `robocar26_yolo11n_seg_256x416.onnx` = `robocar26_v2.onnx` |

The real model on sim frames: racetrack segmented at ~0.95 confidence; the planter boxes come out as
obstacles (~0.94), like on the car.

Not simulated: SLAM (cuVSLAM is Jetson-only; the sim runs the EKF on wheels + gyro, like a SLAM dropout),
tire slip, battery sag.

## Findings: making the sim match the car (2026-12-08)

1. **Middleware.** Fast DDS can't connect Isaac (Windows) and WSL under mirrored networking: WSL has no address of
   its own (it shares the host's), and Fast DDS drops loopback locators of a participant whose machine id differs
   (Windows vs WSL). Discovery half-worked, data never flowed. rmw_zenoh_cpp over TCP to a router on 127.0.0.1 works
   (Isaac ships rmw_zenoh 0.2.9, WSL apt 0.2.13; they talk). `ros2 topic echo` still sees nothing from Isaac (QoS
   adaptation across the versions), so scripts use rclpy subscribers (`wait_topic.py`). `ros2 topic pub --once`
   waits for a subscriber: give it a timeout.
2. **Clock.** WSL's clock was 0.5-1 s behind Windows. Isaac stamps messages with Windows time, so sensor data looked
   up to 1 s in the future to the EKF / TF / costmap age checks. Fixed with chrony on the Hyper-V PTP clock.
3. **Depth is a pinhole image on the real car.** The OAK's RGB is distorted (rational model), but its depth aligned
   to RGB is not: on 40 dataset1 depth frames the floor read with K alone is flat (94% of points within 1.5 cm of a
   plane, edge residual 0.0 cm), read through the lens model it bows (38%, edges -2.5 cm). The stack uses K alone.
   The sim had warped depth through the lens like the RGB: the floor came out as a bowl rising 5-11 cm toward the
   image edges, the obstacle node never found a floor plane, and the costmap never started ("waiting for the
   costmap"). Now: depth resampled to the K pinhole (`depth_pinhole()`).
4. **Splat depth on the floor.** Raw splat depth puts the floor 3-7 cm low with rays reaching 0.6 m below it (41%
   within 1.5 cm). `--depth floor` (default): pixels whose splat point is below 6 cm above the ground (or missing)
   get the exact ground-plane depth; everything standing up keeps the splat depth.
5. **Floaters.** Faint Gaussians hang along the recording camera's path (= the car's line) and came through as
   points 0.1-0.6 m up; the costmap piled them into obstacles until the car was boxed in. The OAK's HIGH_DENSITY
   preset runs a 7x7 median on the device; the sim does the same (`--depth-median 7`). Floor after all of this:
   100% within 1.5 cm (real 94%: real floor bumps and stereo failures are not modelled).
6. **Terrain.** The level car at z = 0 saw the scanned floor ~2 deg tilted and several cm off; the car now follows
   the ground fitted to its own recorded poses.

## The real problem (2026-12-08 courtyard bags)

`tools/bag_metrics.py` on the T7 recordings:

| Run | Steer in tight turns | Full lock | Speed in tight turns | Reversals/min | Min radius (odom) |
|---|---|---|---|---|---|
| Manual lap (051301) | 0.229 rad | 1.7% | 0.295 m/s | 0 | 0.88 m |
| AUTO 0.4 m/s (052654, 053248, 053749, 054103) | 0.30 rad | 11.6-31% | 0.36-0.38 m/s | 2.1-7.6 | 0.65-0.75 m |
| AUTO 0.3 m/s (050230) | | 35% | | 8.5 | |

Most reversals are "track lines lost: reversing along own path" in the tight U-turn.

`tests/nav_sim_check.py courtyard` (the 2D sim) passes 12/13 but does **not** reproduce the reversals, so
it cannot be used to tune this.

## Night and the planter U-turn (2026-12-08 evening)

What the car did that night: in the planter U-turn it lost the white lines, reversed, found them, drove back into
the same spot at full lock, 3 times in 17 s. The sim had to reproduce that before anything was tuned.

### What had to change in the sim first

1. **Floaters in the car's own path.** The dataset1 splat was trained from the car's camera, so the space the
   car's body swept through had no views to remove faint Gaussians (opacity median 0.20). The sim camera saw them
   as obstacles in the lane (stops at s 15.5 and 16.6). `tools/filter_swept.py` drops low-opacity Gaussians inside
   the swept volume of the recorded poses (`track_splat_metric_swept.ply` -> `sim_scene_swept.usda`, the scene for
   every run below).
2. **Phantom near depth.** Splat depth is alpha-weighted and not normalized: a faint far pixel reads as 0.4-0.7 m
   away. Real OAK depth has a median of 0 such points per frame, the sim had 56-248. `depth_support.py`
   (`--depth-support 1`, default) keeps a point at depth d standing above the floor only if the rows between it and
   the floor row for d also read near d (a real object is supported down to the ground); otherwise it is dropped.
   With 1 + 2 the car does full laps (no in-lane "blocked: waiting").
3. **The centerline.** `tests/courtyard.npz` (aligned to the splat) is off the yellow dashes by 0.157 m median,
   up to 0.48 m in the U-turn, so off-track counts were wrong. `track_dataset1_lines.npz` is built from the real
   frames instead (`tools/linecheck/track_lines_map.py`: line finder on every 3rd dataset1 frame, projected with the
   recorded poses and the floor depth; 320k dash points, 596k white line points), centerline = dash center
   (refined twice, |offset| median 2 mm), half width per point = dash center to white line center:
   **0.638 m median (p10 0.606, p90 0.710)**, 1.22-1.28 m line center to line center. Off-track = a corner of the
   car past the center of a white line (`run_laps.py --lines`, `tools/summarize_runs.py`).
4. **Night camera.** `--night-contrast C --night-noise N` (I' = m + C (I - m) + grain). Calibrated on the real
   night frames (`tools/linecheck/night_calib.py`): at dataset1 brightness (C 1.0) the sim lines are about as bright
   as the real ones (slightly harsher); the 12-08 evening (white lines V 88-105 on a floor of 23-66) is
   **C 0.6, N 5**: the line finder then finds no line in 33% of the U-turn frames, like the car.
5. **Clock steps.** Windows' time service stepped the clock -1.48 s during one run; chrony slews, so WSL stayed
   1.6 s behind for the rest of the run, every costmap looked 1.6 s old and the planner stopped ("costmap 1.6 s old:
   stopped"). That run (C) was repeated. If it happens again: `chronyc makestep` in WSL.

### Line finder in the U-turn at night (real frames + replayed sim poses, `tools/linecheck/`)

- The yellow dashes stay visible when the white lines go: at C 0.6, 2 or more dashes are in view in 92% of the
  U-turn frames.
- So a missing white line can be put back from the dashes: `linefind.yellow_edges` chains the dashes in view
  (nearest first, gaps < 0.7 m, turns < 60 deg) and offsets the chain by the half width on both sides. On the real
  night frames the virtual line lies **8-12 cm (median) from the real line** where both are seen.
- Costmap: `virtual_lines` (default false). Virtual cells are walls only where no real line was seen within
  `virtual_line_clear_m` (0.2 m), and only for `virtual_line_keep_s` (1.5 s) after the last dashes were seen.

### Backing up "0.00 m"

The obstacle node checks the path along the current `/ackermann_cmd` steering. When the car backs up, the steering
flips, the obstacle is off that path, reads clear, and the back-up ended at once: "backed up 0.00 m" in the car's
runs 050230 and 054103 and in the sim. `backup_full_distance: true` backs up the whole distance whatever the
obstacle node says.

### Results: dim night (C 0.6, N 5), 5 laps from s = 12, swept scene

Each row is one run (`~/sim_runs/x_<name>`); off-track = events with a corner past a line center (worst overshoot);
"in U-turn" = reversals at s 31.5-36.5; backups = "stuck (...): backing up"; nothing tuned in car.yaml.

| navigation.yaml | Laps | Reversals per lap | Rev/min | Rev in U-turn | Full lock | Min radius | Off-track (worst) | Obstacle stops | Lines lost | Backups (0.00 m) | End |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V: car before 8330d03 (max_lateral_accel 1.5) | 0 | - | 1.9 | 2 | 5% | 0.84 m | 2 (22 cm) | 0 | 2 | 0 (0) | stuck at s=33.3 |
| A: car today (0.12, back-up ends when clear) | 0 | - | 1.8 | 2 | 6% | 0.84 m | 3 (23 cm) | 0 | 2 | 0 (0) | stuck at s=32.9 |
| B: A + backup_full_distance | 0 | - | 1.9 | 2 | 9% | 0.84 m | 2 (28 cm) | 0 | 2 | 0 (0) | stuck at s=32.9 |
| C: B + retrace_min_m 0.8 | 0 | - | 1.8 | 2 | 6% | 0.84 m | 3 (21 cm) | 0 | 2 | 0 (0) | stuck at s=33.0 |
| D: C + nogo_radius_m 0 | 0 | - | 1.9 | 2 | 3% | 0.84 m | 2 (23 cm) | 0 | 2 | 0 (0) | stuck at s=32.9 |
| G: B + retrace_keep_trail | 0 | - | 3.8 | 6 | 23% | 0.84 m | 10 (35 cm) | 0 | 6 | 0 (0) | stuck at s=33.4 |
| E: B + virtual_lines | 5 | [0, 1, 0, 0, 2] | 0.3 | 0 | 14% | 0.84 m | 5 (60 cm) | 2 | 1 | 2 (0) | done (virtual lines in 61% of updates) |
| E2: E again | 5 | [0, 0, 0, 1, 0] | 0.1 | 0 | 13% | 0.84 m | 4 (11 cm) | 1 | 0 | 1 (0) | done (virtual lines in 64% of updates) |
| I: E + nogo_radius_m 0 | 5 | [0, 2, 0, 0, 0] | 0.2 | 2 | 13% | 0.84 m | 4 (18 cm) | 2 | 0 | 2 (0) | done (virtual lines in 62% of updates) |
| F: E + retrace_min_m 0.8 | 5 | [2, 0, 3, 0, 0] | 0.5 | 5 | 13% | 0.84 m | 4 (86 cm) | 3 | 2 | 3 (0) | done (virtual lines in 57% of updates) |
| H: E + retrace_keep_trail | 4 | [1, 1, 1, 0] | 0.6 | 3 | 14% | 0.84 m | 6 (71 cm) | 4 | 1 | 4 (0) | stuck at s=34.8 (virtual lines in 53% of updates) |
| C': C with retrace_min.patch's logic (T7) | 0 | - | 2.6 | 3 | 11% | 0.84 m | 3 (18 cm) | 0 | 3 | 0 (0) | stuck at s=33.0 |
| F': F with retrace_min.patch's logic | 5 | [0, 2, 0, 0, 0] | 0.2 | 0 | 14% | 0.84 m | 1 (2 cm) | 2 | 0 | 2 (0) | done (virtual lines in 60% of updates) |

All runs without virtual lines end at the U-turn entry (s 32.9-33.4, where the line finder sees no white line at
C 0.6) after "no track lines after reversing 0.4 m: stopped" or "lost 3 times in 30 s". `retrace_keep_trail` (G)
gives the real car's loop exactly: lines lost at 60.5 s, 66.2 s, 71.6 s, found again in between, same spot each
time, then the 3-in-30-s stop. Backing up further (C, G) does not help: the car comes back to the same place with
the same view. C and F were first run with a version of retrace_min that could not drive on from "stopped"; C' and F' use
the logic of `retrace_min.patch` on the T7 (now in planner_node.py, default 0): C' gives the car's loop (3
reversals in 12 s, then stopped), F' 5/5 laps like F. `nogo_radius_m` 0.15 vs 0 makes no difference without virtual lines (C vs D: both stop before a
no-go mark matters); with virtual lines (E, E2 vs I) it makes no difference either: 5/5 laps each, 0-2
reversals. The no-go marks are not what decides the U-turn.

With virtual lines the car still crosses the line on the inside at the U-turn exit (s 33.3-33.5) in some
laps: 4-5 events per 5 laps, mostly under 20 cm, worst 60-86 cm. That is where the dashes have a gap
(the junction of the two curves), so both the virtual line and this centerline are least sure there.

### Results: dataset1 brightness (C 1.0), 5 laps

| navigation.yaml | Laps | Reversals per lap | Rev/min | Rev in U-turn | Full lock | Min radius | Off-track (worst) | Obstacle stops | Lines lost | Backups (0.00 m) | End |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: car today | 1 | [2] | 1.5 | 0 | 18% | 0.84 m | 13 (166 cm) | 6 | 1 | 6 (0) | stuck at s=24.2 |
| E: B + virtual_lines | 5 | [1, 4, 0, 1, 4] | 1.0 | 0 | 24% | 0.84 m | 0 | 10 | 0 | 10 (0) | done (virtual lines in 61% of updates) |

Today's car (A) failed elsewhere at normal brightness: at the start of the top-left curve (s 24.2) the outer white
line has a gap in the paint; the corridor slid out through it and the car went into the planter (8 off-track,
stuck nose-in). With virtual lines the dashes close the gap: 5 laps, 0 off-track.

### The same two settings on the scene with the phone video (sim_scene_combo, dim night)

| navigation.yaml | Laps | Reversals per lap | Rev/min | Rev in U-turn | Full lock | Min radius | Off-track (worst) | Obstacle stops | Lines lost | Backups (0.00 m) | End |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: car today | 0 | - | 2.6 | 3 | 19% | 0.84 m | 2 (54 cm) | 0 | 3 | 0 (0) | stuck at s=33.2 |
| E: B + virtual_lines | 5 | [0, 0, 0, 0, 0] | 0.0 | 0 | 11% | 0.84 m | 2 (3 cm) | 0 | 0 | 0 (0) | done (virtual lines in 59% of updates) |

Same conclusion: today's car stops at the U-turn entry, virtual lines get round. The U-turn exit crossings of up
to 60-86 cm with virtual lines on the dataset1-only scene are gone here (worst 3 cm) and so are the obstacle stops:
part of them came from the smeared floor off the recorded line, not from the planner.

### Sim vs the real car (validation)

| | Real (12-08 AUTO 0.4 m/s) | Sim, today's car at dim night (V, A) |
|---|---|---|
| Min turn radius | 0.84 m (tape), 0.83 m (bags) | 0.84 m |
| Where it fails | planter U-turn, lines lost | planter U-turn entry, s 32.9-33.4, lines lost |
| Loop | reverse ~0.5 m, full lock into the same spot, 3x in 17 s | A: once, then "after reversing 0.4 m: stopped"; with `retrace_keep_trail` (G): 3x in 11 s |
| Reversals/min | 2.1-8.5 | 1.8-1.9 (V, A), 3.8 (G) |
| Full lock | 11.6-35% | 3-9% (V-D), 23% (G); 14-24% with virtual lines |

The sim reproduces the failure (where, why, the loop); the counts per minute are lower because the sim run stops
after the first loop instead of being put back on the track by hand.

### What to try on the car (sim only so far: needs a track test)

1. `virtual_lines: true`. The only change that got past the U-turn at night (E, E2, I, F 5/5 each, H 4/5, vs 0 laps
   for every setting without it) and it also fixed the paint gap at s 24.2 at normal brightness.
2. `backup_full_distance: true` (fixes "backed up 0.00 m"; no effect on the U-turn).
3. `nogo_radius_m`: 0.15 or 0, no difference in the sim (I vs E, E2; D vs C).
4. Not worth it: `retrace_min_m: 0.8` (no laps gained, F has more reversals than E), `retrace_keep_trail`
   (reproduces the loop, H 4/5).

The committed navigation.yaml keeps today's car behavior (virtual_lines false, backup_full_distance false,
retrace_min_m 0, retrace_keep_trail false); the experiment files are in `~/sim_runs/params/`.

max_lateral_accel 1.5 (V) vs 0.12 (A): no difference at night; both stop at the U-turn entry.

## The T7's 2D sim on a whole courtyard lap at night (2026-12-09)

`tests/nav_sim_check.py` with `COURSE=courtyard NIGHT=1 YELLOW=1 OBSTACLES=none`, run on the PC (domain 80), each
setting from a copy of navigation.yaml. It never completes the night lap; at day (`NIGHT` unset) it does, 13/13,
with `virtual_lines: true` too.

Three problems in the 2D sim itself, before the stack:

1. **Fast DDS lost the drive commands** in about half the runs: the planner sent 0.4 m/s on `drive_auto`, the mux
   never passed it on (`ackermann_cmd_mux` silent, gate "idle (no commands)"), the car sat at the start for the whole
   lap. A new participant joining (a `ros2` probe) unstuck it. Over rmw_zenoh_cpp (router on 127.0.0.1:7447, as the
   Isaac sim uses) it never happened. The earlier "max speed 0.00 m/s" results were this, not the stack.
2. **The yellow dashes were drawn from x + y**, not along the track: where the track runs diagonally a "dash" was
   1.8 m long (and the gaps as long), exactly where the virtual-lines car stopped. Fixed in `tests/simworld.py`
   (`PathTrack.arc_s`: 30 cm on / 30 cm off along the centerline, longest piece now 0.38 m).
3. **Lamp glare**: the night lamps' hot spots on the floor read as white line in the middle of the road, and the
   warm light makes yellowish speckles beside the white lines. On the real night frames neither shows up like this.

What the stack did there (Zenoh, fixed dashes):

| navigation.yaml | How far | Why it stopped |
|---|---|---|
| A: car today | 3/4 lap, another run ~15 m | night lines lost; it drifted over a line (right U-turn, bottom left) and stopped on scenery / "no track lines" |
| E: virtual_lines | 4-5 m | virtual lines across the road in the first S-curve: "blocked: waiting for the way to clear" |
| E + `backup_full_distance` | 4-5 m | same, after 0.3 m back-ups |
| E, linefind checks 1 + 2 (below) | ~14 m: S-curve and left loop | lamp glare read as line in the road on the bottom straight; it swerved off at s 14.5 |

**Virtual lines across the road** (costmap recorded once a second, then the frames rendered offline through
`floor_lines` + `yellow_edges`): (1) one dash in view, cut off by the image edge or a blob, about square: its "long
axis" pointed across the road; (2) a chain step from the center dash to a yellowish blob 0.6 m to the side (inside
`max_gap` 0.7). Two checks in `linefind.yellow_edges`:

1. one dash alone gives the direction only if it is at least `min_elong` = 2x as long as wide;
2. the next dash in the chain must lie along the dashes' own long axis (within `max_axis_deg` = 45 deg).

A third check (only dash-shaped pieces, >= 8 cm and 1.5x as long as wide) cleaned up the 2D sim's speckles but
dropped real dashes at the U-turn entry in Isaac (crossings with no virtual line in view, worst 44 cm): not kept.

Cost of checks 1 + 2 elsewhere:

| | virtual edges made (approach / U-turn) | distance to the real line, median (approach / U-turn) |
|---|---|---|
| real night frames, before | 100% / 100% | 8.0 / 11.9 cm |
| real night frames, checks 1 + 2 | 97% / 97% | 7.9 / 11.2 cm |
| Isaac replay frames, before | 98% / 100% | 8.7 / 12.4 cm |
| Isaac replay frames, checks 1 + 2 | 96% / 100% | 8.6 / 12.4 cm |

Isaac, dim night, sim_scene_combo, `virtual_lines: true` (E), 5 laps each:

| linefind | Laps | Reversals per lap | Off-track (worst) | Obstacle stops |
|---|---|---|---|---|
| before (c_E) | 5 | [0, 0, 0, 0, 0] | 2 (3 cm) | 0 |
| before, again (c_E5) | 5 | [0, 0, 1, 0, 1] | 4 (8 cm) | 2 |
| checks 1 + 2 (c_E4) | 5 | [0, 0, 0, 0, 1] | 5 (10 cm) | 1 |
| checks 1 + 2 + dash shape (c_E3) | 5 | [0, 1, 0, 0, 0] | 5 (44 cm) | 1 |

Checks 1 + 2 are within the run-to-run spread of the old code on the scene that matches the track, and they remove
the across-the-road failure the 2D sim found. Both only act with `virtual_lines: true` (off on the car).
The 2D sim's night lap stays out of reach for a reason the car doesn't have (glare in its lamp model); the Isaac
scene, built from the real night frames, is the one to judge the night by.

## Obstacles on the night courtyard lap (Isaac, 2026-12-09)

Scene `sim_scene_mixed_combo.usda` (dataset1 + phone-video track, dim night: `--night-contrast 0.6 --night-noise 5`), 4 cones and the
two chair splats (green, orange; 0.53 m, colliders 0.68 x 0.59 m), 5 laps per setting.

**Chairs inside the track (my first placements, harder than the real course):**

| setting | orange chair (~1 m after the planter U-turn exit) | laps | end |
|---|---|---|---|
| A: car today | centered | 0 | green chair (s 14.2): "backed up 0.01 m" (backup_full_distance false), then waited |
| E: virtual lines + full back-up | centered | 0 | orange chair (s 36.8): gaps 0.34 / 0.40 m < car + margin 0.38 m: waits, as designed |
| E | 0.2 m to the inside of the turn | 0 | orange chair: the gap is on the outside; full lock (0.84 m) can't turn back around it |
| E | 0.2 m to the outside of the turn | 4 | lap 5, green chair (s 14.2): reached from mid-lane, 0.30 m of back-up is too little room to steer round |

**The real course** (user, and the dataset2 bag `20261207_064027` on the T7, 310 frames looked at): chairs are never in the
middle; they stand on a white line with 30-40 % of the chair inside the track. Cones stand in the lane, mostly halfway between
the dashes and a line, either side, 4-6 a lap, moved between laps; small flat disc markers too (left out: a few cm high).
Scene `sim_scene_real_combo.usda`: both chairs 35 % inside the line (over 1 m of lane open beside them), the cones as before.

**Bug found there: the green chair counted as yellow paint.** On this layout E stopped at the green chair on lap 1 although
the lane beside it was open. The costmap's line layer had a wall 0.1-0.5 m left of the middle beside the chair: the chair's
lime green (HSV hue ~35) passes the yellow-paint test (hue 12-40), its feet are on the floor, so they passed as dashes, and
the virtual edge 0.61 m from them closed the open side of the lane. Not only the sim: in the real dataset2 frames the green
chair's legs pass the same test (18 % of the chair's pixels in frames 12-13, 61-73 % in frames 33 and 70, where its legs stand
on the floor). Picture: `C:\Users\cngam\isaac_assets\videos\yellow_mask_chair.jpg` (pink = passes as yellow).

Fix (`linefind.pair_with_yellow`): a blob of the paint color that runs on up something standing (depth: above the floor
plane, the same test that takes it out of the floor) is not paint; blobs with >= 15 standing pixels (or 20 % of their floor
pixels) are dropped. Dashes are all floor. It acts wherever the yellow is used (pairing the white lines with the dashes, on the
car too, and the virtual edges). Setting `y_drop_standing` (default on).

| run (E, real layout) | laps | end |
|---|---|---|
| before the fix | 0 | lap 1, green chair: the fake edge beside it, "blocked: waiting" |
| with the fix | 1 (0 reversals, 0 off-track) | lap 2, green chair: stopped 0.4 m short pointing at it, then waited (below) |

2D sim day courtyard lap with the fix: 13/13 (as before).

**Next: the wait after 2 back-ups.** The planner leaves "blocked: waiting for the way to clear" only when the corridor is open
AND nothing is within slow_m (0.46 m) straight ahead (steer 0). Stopped pointing at a chair beside an open 0.7 m lane, the
chair reads 0.42 m straight ahead forever.

**Real-size chairs.** The chair splats were bigger than the real chairs (colliders 0.68 x 0.59 m green, 0.79 x 0.68 m
orange; real 0.53 m): scaled across to 0.53 m, height kept (`sim_scene_real2_combo.usda`). E, 5 laps: **2 laps, never over a
line**, stuck at the green chair on lap 3.

**Why it stalls at the green chair: the right line is missing beside it.** The costmap's live view (camera with the found
line pixels, saved for the run) shows the right white line beside the chair not found at all at night (faint, in the
chair's shadow), and the planner's corridor replayed on the recorded costmap is open past where that line must be, up to
1.2 m right of the car: the free floor outside the track counted as corridor. The planner steered right toward / around
the outside of the chair (car at -32 deg to the track), then stood pointing at the line with the chair beside it.
A tried "leave the wait at 0.26 m" (`wait_release_m`) gave 2 laps but drove ~2 m off the track around the outside of the
chair on lap 3: dropped.

**Fix: `one_line_bound_m` (planner, default -1 = off, as before).** With one line found in a row of the corridor, the car's
center stays within track width - this of it; with none in a row, the last row's edges hold (a dash gap, a shadow or an
object hiding the paint no longer opens the corridor). Sim setting 0.19 (half the car + margin).

| E, real layout, real-size chairs | laps | reversals / lap | rev/min | obstacle stops | off-track (worst) | end |
|---|---|---|---|---|---|---|
| without | 2 | 2, 6 | 2.3 | 9 | 1 (0 cm) | lap 3, green chair |
| `one_line_bound_m: 0.19` | 3 | 1, 2, 1 | 1.0 | 6 | 2 (11 cm, lap 3) | lap 4, green chair |

**Stopping and backing up (E, real-size chairs, 10 stops):** the stop came with the bumper 0.10-0.18 m from the obstacle
(target 6 in = 0.155 m); each back-up drove its whole distance, 0.29-0.37 m (to ~1.5 ft away); never touched: closest
0.078 m, while turning close past a chair at walking speed.

**The model's track mask as a hard edge: `offtrack_cost: 99` (setting, no code).** The costmap already marks floor the
model calls not-track as "off track", but at cost 70, which the planner's corridor (free = cost < 99) treats as drivable:
beside the chair the model had the outside of the line right while the line finder had no line there. At 99 the car's center
may not go where the model says off the track.

| E + `one_line_bound_m: 0.19` | laps | reversals / lap | rev/min | obstacle stops | "blocked: waiting" | off-track (worst) |
|---|---|---|---|---|---|---|
| `offtrack_cost` 70 | 3 (stuck lap 4, green chair) | 1, 2, 1 | 1.0 | 6 | 2 | 2 (11 cm) |
| `offtrack_cost` 99 | **5 / 5** | 2, 1, 1, 0, 1 | 0.5 | 5 | 0 | 5 (13 cm) |

All 5 line touches (2-13 cm of the car's outline past the line's center) are in the planter U-turn (s 33-34), none at an
obstacle: the U-turn is tighter than the car's 0.84 m full-lock circle, as without obstacles (same 6-13 cm there).
Best sim setting so far: E (virtual lines, full back-up) + `one_line_bound_m: 0.19` + `offtrack_cost: 99`; the car's
navigation.yaml keeps 70 / -1 until a track test.

## A person in the lane, and the Nano's CPU/RAM (Isaac, 2026-12-09)

**Test.** `--people stand@25:10:2.2`: a person stands in the middle of the lane at s 25; once the car has been within
1.5 m of them for 10 s they walk 2.2 m to the side (off the track) and stay there. Dim night, dataset2 obstacles, 2
laps. The rule (from the user): stop, never back up toward the person or go round them, drive on only once they are
gone and the path is clear.

| Planner | Laps | Closest bumper to the person | What happened |
|---|---|---|---|
| E6 (no person hold) | 2 | - | drove past them: the model's "person" flickers frame to frame; between sightings the planner saw a plain obstacle, backed up and went round |
| + hold while the model saw them in the last 2 s | 0 | 0.3-0.5 m beside | waited, then went round: the person stood 0.3-0.5 m beside the path, outside the obstacle node's path check |
| + depth anywhere in a 1.2 x 1.2 m box ahead | 0 | 0.74 m | waited correctly, never drove on: a fixed object near the left line kept the box "occupied" |
| + depth only where the model last saw them | 0 | 0.68 m | waited, drove on after they left, then stuck in the U-turn: it saw the person again, now standing beside the track, and waited for good |
| **+ only if that spot is in the planned path's way** (`person_hold_s: 2.0`, now the default) | **2/2** | **0.56 m** | stopped, waited ~11 s while they stood there (no back-up, no going round), drove on ~2 s after they left, passed them standing beside the track on lap 2, 0 off-track |

Also needed (`yellow_object_margin_px: 6`, default 0): with the green chair's bottom edge right on the floor, its
legs and lower slats (yellow-green, touching the floor) still read as a dash and made a false virtual line through the
chair (stuck at s 14.5). Yellow pixels within 6 px of a model obstacle/person mask are no longer dashes.

**The Nano's budget in the sim.** `NANO_CPU=0.95 NANO_MEM=3.5G bash run_setting.sh ...` runs the driving nodes in a
systemd scope with that much CPU (PC cores) and memory, and logs CPU / throttling / memory to `nano_load.csv`
(summary in `nano_cap.txt`). The model (nn_sim) runs outside the cap: on the car it runs on the OAK. Why 0.95: the
Nano's line-finder benchmark (`/mnt/t7/robocar/linebench`) takes 10.6 ms/frame on the Nano (d167303) and 2.85 ms on
this PC (Ryzen 7 9800X3D), so a PC core ~ 3.7 Nano cores; with VIGS running ~3.5 of the Nano's 6 cores are left for
driving. The person run above (2/2) ran under this cap.

### Barrier across the track (test D from the car, 2026-12-09)

6 red cones across the straight at s 18.5 (`sim_scene_barrier_combo.usda`), dim night, Nano cap, 1 lap attempt each:

| Planner | Stops (bumper at the decision) | Backed up | Then | Car middle, max off center | Off-track |
|---|---|---|---|---|---|
| E8 (car's back-up: steer 0.25 rad away from the side) | 2 (blocked, 0.17 m) | 0.32, 0.30 m | "blocked: waiting for the way to clear" | 0.10 m | 0 |
| E8 + `backup_line_check: true` | 2 (0.11, 0.08 m) | 0.35, 0.38 m | waiting | 0.04 m | 0 |

On this straight the back-up stays ~0.4 m inside the lines either way; the Nano stadium sim's 3-7 cm overshoot does
not show here. `backup_line_check` (default off) picks the back-up steering (0.25, 0.12, 0, the other way) whose
reversing arc keeps the car's outline off the line cells; it costs one short arc check per back-up.

**Two harness bugs found on the way:** a capped run's `$!` was the load sampler's, so the stack outlived the run and
the next run had 2-5 planners and EKFs at once (fixed in run_setting.sh; the 5-lap night run above ran alone). And
with a second EKF the costmap's grid shift got a jump larger than the grid, wrapped its slice indices and the node
died; `Grid.follow` now clears and recenters on such a jump (could also happen on the car after an EKF/VO reset).

### By day, and a retry that made it worse (2026-12-09)

Same layout and settings (E8 = E6 + person hold + yellow margin), dataset1 brightness (no night filter), Nano cap:

| Setting | Laps | Rev/min | Off-track (worst) | Obstacle stops | End |
|---|---|---|---|---|---|
| E8, night (C 0.6, N 5) | **5/5** | 0.4 | 2 (18 cm) | 4 | done |
| E8, day | 4 | 1.0 | 2 (7 cm) | 9 | lap 5: met the red cone (s 29) angled 24 deg toward the inside; the corridor between the cone and the inside line was 5 cm; 2 back-ups, then "blocked: waiting" for good |
| E8 + backup_line_check + `wait_retry_s: 8` (after waiting 8 s at a non-person: back up 0.6 m straight, retry, max 2), day | 1 | 3.6 | 4 (266 cm) | 9 | lap 2 at s 24 (curve start, paint gap in the outer line): the corridor led out through the gap; every retry drove further out (2.8 m off) |

`wait_retry_s` was dropped (not committed): waiting is the safe end when the corridor is wrong, and the retry turns a
stop into a drive off the track. Open by day: the outer line's paint gap at s 24 with obstacles in view (without
obstacles, virtual lines closed it: 5/5, 0 off-track).

`model_obstacles: true` (costmap marks where the bottom of each model obstacle mask meets the floor, beside the depth
points), night, Nano cap: **5/5, 0 off-track** (E8: 2, worst 18 cm) but 1.2 rev/min and 11 obstacle stops (E8: 0.4
and 4): the car stops and backs up more for the same obstacles. A trade, not a clear gain; it stays off by default.

**Day, repeat run: 3 laps** (stuck at s 25.6 after leaving the track at s 22-23, 1 off-track event). The cause is in the
line finder, not the planner: by day the yellow dash right in front of the car is read as a **white line** (red in the
live view), a wall in the middle of the lane; the corridor squeezed right past the blue cone (s 21.2) and out across
the outer line, where the paint gap at s 24 let it go on. So by day E8 is 3-4/5 with obstacles vs 5/5 at night. Next:
the yellow test for bright, low-saturation dashes close to the camera (`yellow_s_min` 60 / `yellow_v_min`), checked
on the real day frames before any change.

### The car's dash filter (ee0e7ce) at night, and the day dash (2026-12-09 morning)

E3 (virtual_lines + backup_full_distance + offtrack_cost 99) with ee0e7ce's dash filter, dim night, Nano cap, 5 laps:

| Layout, setting | Laps | Rev/min | In U-turn | Off-track (worst) | Virtual lines in | Lone dash turned down |
|---|---|---|---|---|---|---|
| obstacles, E3 + ee0e7ce | 5/5 | 0.8 | 1 | 6 (22 cm) | 28 % | - |
| U-turn, E3 + ee0e7ce (run 1) | 5/5 | 1.5 | 8 | 9 (64 cm) | 28 % | - |
| U-turn, E3 + ee0e7ce (run 2, S0) | 5/5 | 1.0 | 2 | 4 (62 cm) | 31 % | 2009 of 6023 frames |
| U-turn, + virtual_dash_on_track false | 5/5 | 0.9 | 1 | 10 (57 cm) | 31 % | - |
| **U-turn, + virtual_dash_min_single_m 0** (S1) | 5/5 | 0.6 | **0** | **0** | **55 %** | 276 of 5864 |
| U-turn, before ee0e7ce (E2, 12-08) | 5/5 | 0.1 | 0 | 4 (11 cm) | 64 % | - |

What cuts the virtual lines at night is the lone-dash rule (one dash alone needs 0.15 m): far dashes break into
pieces (kept dashes: median 0.10 m long, 3-4 cm wide), so in a third of the frames the only dash in view is too short.
The on-track rule and the size rules cost little here (logged rejections are < 5 cm specks; "near a line" 4-10 per
run). Width can't tell night dash pieces from the stadium's 2 cm carpet slivers, so the carpet guard should be the
on-track rule. Both thresholds are parameters now (`virtual_dash_min_len_m` 0.05, `virtual_dash_min_single_m` 0.15,
the car's values) and /costmap/status counts `single_dash_rejected`, `dashes_kept_n`, `dashes_rejected_n`.

**The day dash, corrected:** the near dash read as a white line by day (above) is the splat, not the line finder: at
s 22 the splat's dash is washed out to cream (saturation 58, the yellow test needs 60); on the real day frames
(T7 linebench ds2_00659, ds2_01379) the near dashes are well saturated and stay dashes. No line-finder change.

More runs on the same question (U-turn layout, dim night, Nano cap, E3 + ee0e7ce): `virtual_dash_min_single_m` 0.15
(car) 2 runs: 1.0 / 1.5 rev/min, 4 (62 cm) / 9 (64 cm) off-track, 28-31 % virtual; **0.08**: 1.0 rev/min, 3 (7 cm),
54 %; **0**, 2 runs: 0.6 / 0.7 rev/min, 0 in the U-turn, **0 / 0 off-track**, 55-56 %. Obstacle layout at 0: 5/5,
4 (12 cm) off-track vs 6 (22 cm), no lost lines vs 6, but 11 obstacle stops vs 2. Person test with the car's E3 (no
one_line_bound): 2/2, stopped 0.50 m, drove on ~1.5 s after the person left. The car's stadium sim decides between 0
and 0.08 (the rule was added for its carpet slivers).
Obstacle layout at **0.08**: 5/5, 0.5 rev/min, 8 off-track (worst 14 cm), 5 obstacle stops, no lost lines, closest
0.052 m: the fewest reversals of the three. Suggested to the car: 0.08, once its stadium sim agrees.
