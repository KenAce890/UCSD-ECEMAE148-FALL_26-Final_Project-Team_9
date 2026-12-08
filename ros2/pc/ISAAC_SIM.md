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
| `.wslconfig` | `networkingMode=mirrored`: in NAT mode the Windows firewall drops WSL -> Windows UDP, so DDS only worked one way |

| File | Role |
|---|---|
| `isaac/robocar_isaac.py` | the car: kinematic bicycle at 200 Hz, OAK-D Pro W camera (RGB + stereo depth), IMU, VESC-style `/odom`, `/sim/ground_truth` |
| `isaac/sim_stack.launch.py` | the car's nodes with the car's configs: mux, gate, ekf_inputs + EKF, obstacle node, costmap, planner, `nn_sim.py` |
| `nn_sim.py` | the OAK's model on the PC: same ONNX as the blob (`robocar26_yolo11n_seg_256x416`), publishes `/oak/nn/detections`, `/oak/nn/instances` like the OAK |
| `isaac/run_laps.py` | holds `/autonomy/enable`, records a bag, counts laps / off-track / reversals from the true pose |
| `isaac/tools/bag_metrics.py` | the same metrics for real bags and sim bags (reversals/min, full lock %, tight-turn steer/speed, min radius) |
| `isaac/tools/fit_dynamics.py` | fits servo dead time / slew and speed lag from real AUTO bags |
| `isaac/courtyard_align.json` | `tests/courtyard.npz` -> splat world (ICP on the track lines, median 0.19 m) |

## Running

```bash
# WSL (Ubuntu 24.04)
source ~/team9/ros2/pc/sim_env.sh                      # Jazzy + sim_ws, domain 42, Fast DDS profile
ros2 launch ~/team9/ros2/pc/isaac/sim_stack.launch.py  [nav_params:=/path/to/navigation.yaml]
# Windows PowerShell
C:\isaacsim\python.bat \\wsl.localhost\Ubuntu-24.04\home\cngamer\team9\ros2\pc\isaac\robocar_isaac.py --headless --start-s 12
# WSL, second shell
python3 ~/team9/ros2/pc/isaac/run_laps.py --laps 5 --out ~/sim_runs/<label>
python3 ~/team9/ros2/pc/isaac/tools/bag_metrics.py ~/sim_runs/<label> ~/sim_runs/<label>/bag
```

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
| Stereo depth | OAK stereo, mm, 640x400 | splat depth (`distance_to_image_plane`) + noise, mm | |
| Odometry | VESC: speed from ERPM, yaw rate from the servo command | same (from the commanded steering, like `vesc_to_odom`) | |
| IMU | BMI270 in oak_imu_frame, gravity + gyro | same, pitched with the camera | |
| Model | blob on the OAK (6 shaves) | the same network as ONNX on the PC, ~17 fps | `robocar26_yolo11n_seg_256x416.onnx` = `robocar26_v2.onnx` |

The real model on sim frames: racetrack segmented at ~0.95 confidence; the planter boxes come out as
obstacles (~0.94), like on the car.

Not simulated: SLAM (cuVSLAM is Jetson-only; the sim runs the EKF on wheels + gyro, like a SLAM dropout),
tire slip, battery sag.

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
