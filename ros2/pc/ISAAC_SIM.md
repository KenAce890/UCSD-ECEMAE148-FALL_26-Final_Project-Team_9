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
| `isaac/courtyard_align.json` | `tests/courtyard.npz` -> splat world (ICP on the track lines, median 0.19 m) |

## Running

```bash
# WSL (Ubuntu 24.04)
source ~/team9/ros2/pc/sim_env.sh                      # Jazzy + sim_ws, domain 42, rmw_zenoh_cpp
ZENOH_CONFIG_OVERRIDE="$ZENOH_ROUTER_CONFIG_OVERRIDE" ros2 run rmw_zenoh_cpp rmw_zenohd &   # the router (run_setting.sh starts it)
ros2 launch ~/team9/ros2/pc/isaac/sim_stack.launch.py  [nav_params:=/path/to/navigation.yaml]
# Windows PowerShell
C:\isaacsim\python.bat \\wsl.localhost\Ubuntu-24.04\home\cngamer\team9\ros2\pc\isaac\robocar_isaac.py --headless --start-s 12
# WSL, second shell
python3 ~/team9/ros2/pc/isaac/run_laps.py --laps 5 --out ~/sim_runs/<label>
python3 ~/team9/ros2/pc/isaac/tools/bag_metrics.py ~/sim_runs/<label> ~/sim_runs/<label>/bag
```

## Scene

- Track: the dataset1 splat (the car's own OAK frames, metric). A retrain with the phone walk-through
  (IMG_5932) for better coverage off the car's line is in progress (video frames registered into dataset1's
  COLMAP model so the metric frame is kept).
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

## Results

(filled in as runs finish; 5 laps per setting, `run_laps.py` + `bag_metrics.py`)

| navigation.yaml | Laps | Reversals/min | Full lock | Min radius | Off-track | Obstacle stops |
|---|---|---|---|---|---|---|
| max_lateral_accel 1.5 (before 8330d03) | | | | | | |
| max_lateral_accel 0.12 (8330d03) | | | | | | |
| max_lateral_accel 0.2 | | | | | | |
