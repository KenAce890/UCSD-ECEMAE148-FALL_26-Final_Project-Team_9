# robocar26 on ROS 2

The car's new driving stack (ROS 2 Jazzy), built one feature at a time. It runs in the class Docker image
(`ucsd_robocar:stable`, which already has the VESC, OAK, EKF and SLAM packages) with our workspace on the T7.

## Roadmap

| # | Feature | Status |
|---|---|---|
| 1 | **Driving base**: VESC, gamepad, safety gate, wheel odometry | ✅ built, bench-tested; needs calibration on the car |
| 2 | **OAK camera in ROS**: color + aligned depth + IMU, on the car's TF, recording to the T7 | ✅ built and tested (USB 2 now; USB 3 profile ready) |
| 3 | **Obstacle perception**: model on the camera + depth → obstacles in the path → `speed_limit`; depth guard for anything the model misses | ✅ built, tested live and in simulated scenes |
| 4 | **EKF pose**: wheel odometry + camera gyro (`robot_localization`) | ✅ built, tested live (still) and in a simulated drive |
| 5 | **Visual SLAM**: RTAB-Map (RGB-D, CPU) → `map -> odom`, loop closure each lap; its visual odometry feeds the EKF | ✅ built, tested live (still) and in simulated laps |
| 6 | **Costmap**: white lines as walls + obstacles + off-track → rolling local costmap; saved line map (prior) | ✅ built, tested in simulated laps; line thresholds need tuning on the real track |
| 7 | **Planner**: track corridor + MPC (OSQP; pure pursuit fallback) → `drive_auto`; around obstacles, backs up when stuck | ✅ built, closed-loop simulated laps; **not driven on the real car yet** |
| 8 | **Splats lap by lap**: keyframes + SLAM poses → nerfstudio set per lap (trained on the PC); compressed stream for VIGS-Fusion on the PC | ✅ car side built and tested; PC side written (`pc/`), not run here |

## How driving works (feature 1)

```
gamepad (hold LB) ─ drive_teleop ─┐
autopilot / MPC  ── drive_auto  ──┴─ ackermann_mux ─ drive_gate ─ ackermann_to_vesc ─ VESC ─ motor + servo
                                                        ▲                             │
                        estop (B / START), speed_limit ─┘                             └─ vesc_to_odom ─ /odom
```

- **ackermann_mux** picks who drives: the gamepad (priority 100) beats the autopilot (50) while LB is held.
- **drive_gate** is the only path to the motor. It sends 50 commands/s and stops the car when:
  no command for 0.25 s · e-stop · above `max_speed` (1.0 m/s) / `max_reverse` (0.5 m/s) / `max_steer` (19°).
  A `speed_limit` (m/s) from the obstacle layer caps speed while it keeps arriving.
- **vesc_to_odom** turns motor speed + steering into `/odom` (wheel odometry, for the EKF later).
- The VESC also has an IMU: `/sensors/imu/raw` at 50 Hz.

Gamepad (F710, switch on **X**): **hold LB** to drive · right stick up/down = speed · left stick left/right = steering ·
**B = e-stop** (stays stopped) · **START = resume**.

## Camera (feature 2)

Our own camera node (`robocar26_perception/oak_node`, depthai 2.34 from `docker/Dockerfile`) runs one camera
pipeline: color + aligned depth + IMU + **the obstacle model on the camera's chip**. It publishes the same topics
the class driver did, so everything else is unchanged; `driver:=depthai` still starts the class driver (no model).

| Profile | Command | Color | Depth (aligned to color) | USB data |
|---|---|---|---|---|
| USB 3 (default) | `./robocar26.sh car` | 640x400 @ 30 | 640x400 @ 30, mm | ~30 MB/s |
| USB 2 (until the cable) | `./robocar26.sh car usb:=2` | 640x400 @ 15, MJPEG | 640x400 @ 15 | ~15 MB/s |
| Recording for splats | `./robocar26.sh car usb:=hires` | 1280x800 @ 30 | 1280x800 @ 30 | ~110 MB/s |

- Topics: `/oak/rgb/image_raw`, `/oak/stereo/image_raw` (depth), their `camera_info`, `/oak/imu/data` (~400/s),
  `/oak/nn/detections` + `/oak/nn/instances` (model results, ~15/s), `/oak/status` (fps, USB, chip temperature).
- The model file goes in `~/t7/models/` (`robocar26_yolo11n_seg_256x416.blob`, from `mycar_obstacle/obstacle_model`).
- The camera hangs on `base_link` at the position in `config/robot.yaml` (measure it!).
- IR dot projector on (0.5): it gives the stereo texture on a plain floor (84% of pixels have depth indoors).
- Color and depth are captured ~8 ms apart (not hardware-synced): under 1 cm at 1 m/s.
- **Measured:** the USB 3 profile on a USB 2 link delays color by 0.2-0.5 s once the VESC and EKF also run
  (the link is full); the USB 2 profile keeps it at ~40 ms. So: `usb:=2` until the USB 3 cable is in.
- `./robocar26.sh record` (with `car` running) records camera + IMU + odometry + commands + TF to
  `~/t7/bags/<date_time>` (MCAP, ~35 MB/s); Ctrl+C stops it cleanly.

## Obstacles (feature 3)

```
model on the camera ─ /oak/nn/detections + instances ┐
aligned depth ───────────────────────────────────────┼─ obstacle_node ─ /speed_limit ─ drive_gate
current steering (/ackermann_cmd) ───────────────────┘        ├─ /obstacles/state, /obstacles/detections (base_link), /obstacles/markers
                                                              ├─ /obstacles/floor (camera height + tilt from the floor)
                                                              └─ http://<car>:8890  (obstacle_viewer.py works unchanged)
```

- **Model objects**: each obstacle / person gets its distance from the depth inside its mask (near face), in
  `base_link`; distances are from the front bumper.
- **Depth guard**: any depth points standing 4-60 cm above the floor in the car's path, even things the model
  missed. The floor is fitted from the depth itself, so camera height/tilt errors don't create fake obstacles.
- **Path**: the car's width + 5 cm each side, bent by the current steering.
- **Speed limit**: obstacles slow from 1.5 ft and stop at 6 in; people slow from 2 ft and stop at 1 ft; and never
  faster than what can still stop in the room left (`sqrt(2 * 1 m/s² * room)`). The nearest thing wins.
- **Safety**: with `car`, the gate allows forward driving only while the obstacle node keeps sending limits
  (camera unplugged or node crashed -> forward blocked, reverse allowed). Steering around and backing up are the
  planner's job (feature 7).
- `/obstacles/floor` measured on the car: camera **0.23 m** above the floor (robot.yaml still says 0.18; measure
  and fix it), tilted ~1.7° down, rolled ~3°.
- **Live view window on the laptop: `python mycar_obstacle/obstacle_viewer.py`** (pip install opencv-python numpy).
  Left: the color camera with see-through masks, each labelled with its class and score (orange obstacle, red person,
  green track; boxes with the distance from the bumper, red box = in the path). Right: the depth map (warm = near,
  black = no depth). Keys: s snapshot, r record video, +/- size, q quit. The color image is only sent while a viewer
  is open, so it costs nothing when nobody watches.

## Where the car is (feature 4)

```
VESC /odom ──────────┐                    (forward speed, steering turn rate: rough)
                     ├─ ekf_inputs ─ /wheel/odom ┐
OAK IMU /oak/imu/data┘             ─ /imu/yaw  ──┴─ EKF ─ /odometry/filtered + TF odom -> base_link
                                     (gyro turn rate: precise)
```

- **ekf_inputs** gives each input an honest uncertainty. It finds "up" from gravity while the car stands
  still, so the camera can be mounted at any angle, and re-measures the gyro's drift whenever the car stops
  (keep the car still ~1 s after starting).
  It exists twice, with the same topics, parameters and math: the C++ port `robocar26_ekf_inputs` (the default:
  `ekf_inputs:=auto` uses it whenever it is built) and the Python original (`ekf_inputs:=py`). The C++ one uses
  about a third of the CPU (~2.3 % vs ~7 % of the Nano; it handles ~400 IMU messages/s). Change both together;
  `tests/ekf_inputs_compare.sh BAG` runs them side by side on a recording and checks they agree.
- **EKF** (`robot_localization`, `two_d_mode`): fuses forward speed + sideways speed = 0 from the wheels with
  the gyro's turn rate. It owns TF `odom -> base_link` (`vesc_to_odom` no longer publishes it).
- The VESC's own IMU reads all zeros (none on this VESC, or switched off), so the camera's IMU is used.
- Visual SLAM (feature 5) adds `map -> odom` corrections and its visual odometry as a third input; this filter stays the smooth local pose.

```bash
./robocar26.sh car usb:=2                                     # base + camera + EKF
./robocar26.sh ros2 run robocar26_localization pose_check     # second terminal: x, y, heading
```


## Visual SLAM (feature 5)

RTAB-Map on the color + aligned depth (`robocar26_localization/launch/slam.launch.py`, settings `config/slam.yaml`):
- `rgbd_odometry`: visual odometry -> `/slam/odom` -> `ekf_inputs` (drops lost frames, sane uncertainty) -> `/vo/odom`
  -> EKF. It catches wheel slip. ~8 results/s (one CPU core), ~150 ms late: the EKF keeps 0.4 s of history for it.
- `rtabmap`: keyframe graph, recognises places it has seen (each new lap) and publishes `map -> odom`.
  Map database: `/data/maps/rtabmap.db` (= `/mnt/t7/robocar/maps`). `map:=new` (default) moves the old one aside,
  `map:=continue` keeps adding, `map:=localize` drives on the saved map without changing it (prior map).
- `/slam/map`: a 2D grid from depth (for viewing; the planner uses the costmap below).
- Two fixes it needed: camera frames are bigger than Fast DDS's default shared-memory segment, so most were lost
  (SLAM saw 3 of 15 per second) -> `fastdds.xml` (loaded by `env.sh`); and the camera node now gives each depth
  frame its color frame's timestamp, so color + depth are exact pairs. RTAB-Map's newer `diagnostic_updater`
  lives in `/opt/rtabmap_libs` so the class image's mux and EKF keep theirs (see `docker/Dockerfile`).

## Costmap (feature 6)

`robocar26_navigation/costmap_node`: 8 x 8 m around the car, 5 cm cells, in `odom`, remembered while driving (so
lines in the blind spot under the bumper are still known):
- **walls** = white lines: bright, not colorful, long strokes, near the model's racetrack mask, put on the floor
  with the floor plane the obstacle node fits from depth (`linefind.py`). Pixels where the depth says something
  stands are not floor, so a white box is not a line.
- **obstacles** = depth points above the floor (`/obstacles/points`); **off-track** = floor the model calls not-track.
- `/costmap/local`: 100 wall/obstacle, 99 = the car's center can't be here (half width + 5 cm), ramp, 70 off-track.
- Line map in the SLAM `map` frame, saved to `/data/maps/lines.npz`; `prior_map:=true` starts with it as walls.
- **Live view for tuning on the track: http://<car>:8891** (camera with found line pixels red, track mask green |
  costmap). Settings in `config/navigation.yaml` (`line_v_min`, `line_s_max`, ...). Tuned only in simulation so far.

## Planner (feature 7)

`robocar26_navigation/planner_node`, 20 Hz, **off until** gamepad **A** (or `/autonomy/enable` true); **X** or an
e-stop turns it off. The gamepad (LB held) always overrides it; the gate still applies the obstacle limit.
- Corridor (`corridor.py`): a 2.5 m path grown from the car toward the middle of the two lines (one line: half a
  learned track width from it); at each 10 cm the free stretch for the car's center. An obstacle splits it: the side
  with room is taken and kept until passed.
- MPC (`mpc.py`): lateral offset + heading error along the path, curvature input, bounds = free stretch, steering
  limit and steering speed; a QP solved by OSQP in ~2 ms. Pure pursuit if it fails.
- Speed: max 0.8 m/s, slower in curves (1.5 m/s² sideways), in narrow gaps, while no lines are seen (0.4).
- **Your obstacle rules**: stopped at 6 in by an obstacle -> backs up until it is 1.5 ft away, nose turning toward
  the free side, then plans again; a person -> waits. Two back-ups in 30 s and still blocked -> waits until clear.
- The obstacle node now counts the distance covered while reacting (speed x (frame age + 0.12 s)), so the car
  stops AT the stop distance.
- Keeps the car's center half the car width + `margin_m` (10 cm) from lines and obstacles (5 cm clipped a cone in
  the courtyard sim: the 48 cm car's corners swing wider when it swerves).
- **Lines lost** (no track line in the 2.5 m ahead for 1.5 s, e.g. off the track or too dark): reverses slowly
  (0.3 m/s, no rear camera) along its own recorded path until the lines are in view again, then drives on. At most
  2.5 m per try and 3 tries in 30 s, else stops and waits to be put back. The stretch it drove without lines is
  marked blocked at its EKF position for 15 min (`nogo_radius_m`), so it doesn't take that way again. A person in
  view still means wait, never reverse. Parameters in `navigation.yaml` (`lines_lost_stop_s`, `retrace_*`, `nogo_*`).
- `/planner/path`, `/planner/corridor` (markers), `/planner/state` (JSON: mode, speed, steering, why).

## Splats lap by lap (feature 8)

`robocar26_mapping/lap_recorder` (on with `car`; `record_laps:=false` to skip): sharp keyframes every 15 cm / 8°
with the SLAM pose; each completed lap writes `/mnt/t7/robocar/splats/<run>/lap_N/` = a nerfstudio training set of all
keyframes so far (undistorted images, depth, poses, start point cloud). `car pc:=true` adds `pc_stream`: JPEG color +
lossless PNG depth at 10/s (~1.4 MB/s) for VIGS-Fusion. The PC side (training lap by lap, VIGS-Fusion launch) is in
[`pc/README.md`](pc/README.md).

## VIGS-Fusion on the car (live splats)

`./robocar26.sh vigs` runs VIGS-Fusion (Gaussian-splatting SLAM on the GPU) next to the car stack in its own
container (`docker/vigs/`, image `robocar26-vigs`), capped at 2.2 GB. It uses the OAK color + depth + IMU, saves
`lap_N.ply` on each lap and `latest.ply` (on `/vigs/save`, every 30 s, at shutdown) to its own folder on
the T7, `/mnt/t7/robocar/splats/vigs/<date_time>/` (a new one each run, so the next splat never overwrites it);
at Ctrl+C `docker/vigs/run_vigs.sh` packs them to `.splat.gz` in the same folder and the container exits, freeing
its memory. Nothing is kept on the Jetson's SD card. It reports on `/vigs/status` (Gaussians, cap, keyframes, tile entries, trimmed,
masked frames). Our changes (`docker/vigs/patch_vigs.py`, applied at build): memory budget (`max_gaussians`
1.5 M, `tile_reserve`, `max_keyframes`), 16-bit depth in mm, headless, lap / on-demand saves, undistortion,
sensor-data QoS, trimming to the track area (`roi_*`: 3 m around where the car has been, 6 m ahead, -0.6..2.3 m
high, no blobs > 0.3 m), people masked out of depth and obstacle edges cleared (from `/oak/nn/classes`), plus
fixes for CUDA 13 (`cub::Max` gone, a sort that no longer fits in shared memory, GPU code in a C++ header) and an
upstream bug (PLY save wrote 64 B per Gaussian for 56: junk after the data).
- **Building it** (`./robocar26.sh vigs` builds when needed, ~15 min with OpenCV / Ceres cached, ~2 h first time):
  VIGS's CUDA files take 3-5 GB each to compile. Swap must be on (8 GB file on the T7: `/mnt/t7/swapfile`) and
  it compiles 1 file at a time (`VIGS_JOBS=1`); 2-6 at once froze the Nano twice (no swap then).
- `pc/splat_pack.py lap_3.ply` packs a PLY to `.splat.gz` (32 B per Gaussian, ~2x smaller) to copy over WiFi.

## Tests

| Test | Needs | Checks |
|---|---|---|
| `tests/gate_check.py` | nothing running | mux priorities, caps, e-stop, speed limit, watchdog, and with `require_speed_limit` (as in `car`): no forward without the obstacle check, reverse allowed (16 checks) |
| `tests/system_check.py` | `./robocar26.sh car` running | all nodes, rates, timestamp ages, camera (sizes, alignment, calibration, content, depth coverage, color/depth timing, position on the car), perception (model rate, speed limit, floor, chip temperature, gate requires it), SLAM (visual odometry tracking, EKF gets it, RTAB-Map updates, map -> odom), costmap (rate, size), planner (off by default; on: commands flow through the gate within the obstacle limit; off again), lap recorder, PC stream (with `pc:=true`), one TF owner, idle = stop, command path down to the VESC numbers including the obstacle limit, e-stop (72 checks; sends a speed command only when the drive battery is off) |
| `tests/perception_sim_check.py` | nothing (own ROS domain) | rendered depth of a floor + boxes with the camera 3 cm higher and 3° more tilted than robot.yaml: floor not an obstacle, floor fit finds the real height/tilt, slow/stop at the right distances, path bends with steering, model person uses person rules, depth guard alone stops when the model is gone (11 checks) |
| `tests/ekf_sim_check.py` | nothing (own ROS domain) | simulated 1 m circle with a sideways-mounted, biased, noisy IMU and 15%-wrong steering odometry: EKF ends within 0.04 m and 2° |
| `tests/slam_sim_check.py` | nothing (own ROS domain) | 2 rendered laps (textured room + track) through the real EKF + RTAB-Map with 6%-wrong wheels: visual odometry keeps up and measures the speed, EKF uses it, loop closure on lap 2, map pose error, 2D grid, TF tree (10 checks) |
| `tests/nav_sim_check.py` | nothing (own ROS domain) | closed loop: rendered camera -> real obstacle node, costmap, planner, mux, gate -> simulated car. Off = no motion; one lap never over a line and around an obstacle; a barrier: stops, backs up to 1.5 ft, then waits (10 checks) |
| `tests/vigs_sim_check.py` | the `robocar26-vigs` image (`./robocar26.sh vigs-test`) | 2 rendered laps with IMU through VIGS-Fusion: status, frames, map grows under the cap, no tile entries dropped, lap / latest PLYs complete, people masked, pose follows the truth, trimmed to the track area, obstacle in the splat, person not, memory under 2.2 GB (13 checks) |
| `tests/splat_pack_check.py` | nothing (no ROS) | `pc/splat_pack.py` round trip: positions / scales exact, colors / opacity / rotations within 8-bit steps, ~2x smaller (7 checks) |
| `tests/imu_axes.py` | the camera running | not a test: measures how the OAK's IMU is turned vs its camera (car level, then tipped forward) and writes `imu_to_camera` into perception.yaml |
| `tests/mapping_sim_check.py` | nothing (own ROS domain) | 2 rendered laps through the lap recorder + PC stream: laps found at the right length, training sets written, poses put the depth back on the floor and the lines, start cloud, stream decodes losslessly (10 checks) |

`tests/simworld.py` is the simulated world (room, stadium track with white lines, boxes) the sims render.
`COURSE=courtyard` (SLAM, navigation, VIGS sims) uses the real courtyard track instead, from the team's metric
splat of it (`tests/courtyard.npz`: 41.5 m lane, 1.4 m wide, 212 boxes for the planters / walls around it). It
renders ~2-4 fps on the Nano next to the stack (the real camera: 15-30), so there the sims drive at half speed and
give the freshness limits 1.6 s (the car's config is unchanged), and the navigation sim renders in a second process.

Run with `./robocar26.sh python3 /ws/tests/<name>.py`.

Last results (2026-12-07, camera on USB 3: 30 fps color + depth, model 17 fps): system 70/71 (model detections
201 ms old, want <= 150), navigation sim stadium 13/13, courtyard day 12/13 (stopped 6 cm short of a barrier that
appears in front: reaction time at the sim's 4 fps), courtyard night 7/13 (loses the lines on the tight right bend;
now stops ~2 m off instead of driving away), SLAM sim courtyard 10/10 with drift limits scaled to the lap, VIGS sim
10/13 (maps, saves, masks, 391 MB; its own pose drifts in the sim: open). Earlier (2026-12-06, USB 2): gate 16/16,
EKF sim 5/5, perception sim 11/11, SLAM sim stadium 10/10, mapping sim 10/10.
Load with everything: ~70% of the 6 CPU cores, 3.8 GB memory (of 7.5). Biggest: visual odometry ~0.75 core,
obstacle node ~0.6, camera node, EKF inputs, RTAB-Map, costmap, planner ~0.35-0.45 each, lap recorder and PC
stream ~0.3 each. Headroom is small: on USB 3 (30 fps) watch the load; `record_laps:=false` and no `pc:=true`
save ~0.6 core. The GPU is still unused (TensorRT not installed); that is where more room would come from.

## Use it (on the Jetson)

```bash
cd ~/t7/ros2_ws
./robocar26.sh car               # everything (planner off until gamepad A)   (Ctrl+C to stop; usb:=2 on a USB 2 cable)
./robocar26.sh car pc:=true map:=continue prior_map:=true   # + stream to the PC, keep the map
./robocar26.sh base              # only drive with the gamepad
./robocar26.sh                   # a shell inside (ros2 topic list, ros2 topic echo /odom, ...)
./robocar26.sh build             # after changing code
./robocar26.sh python3 /ws/tests/gate_check.py   # bench check of the mux + gate (base not running)
```

Don't run DonkeyCar (`manage.py drive`) at the same time: both want the VESC.
Code lives in the repo (`ros2/`); copy it to the car with
`rsync -a --exclude build --exclude install --exclude log ros2/ jetson@<car>:t7/ros2_ws/`.

## Calibrate (car on a stand first, drive battery on)

All numbers are in `src/robocar26_bringup/config/car.yaml`; `./robocar26.sh build` after each change.

1. **Gamepad**: `./robocar26.sh ros2 topic echo /joy` and move each stick; if speed or steering is on the
   wrong stick or backwards, fix the axis / sign of `scale` in `config/joy.yaml`.
2. **Direction**: wheels up, hold LB, push the right stick up a little. Wheels must turn forward; if backward,
   make `speed_to_erpm_gain` negative (both places). Left stick left must steer left; if not, flip the sign
   of `steering_angle_to_servo_gain` (both places).
3. **Straight trim**: on the floor, drive slowly straight 3 m. Drifts left → raise
   `steering_angle_to_servo_offset` by 0.01 (drifts right → lower). Note: the gain is negative.
4. **Speed**: base running; in a second terminal
   `./robocar26.sh ros2 run robocar26_bringup calibrate_speed --ros-args -p distance:=2.0`, then drive the car
   slowly and straight 2 m (tape marks) with the gamepad; copy the printed `speed_to_erpm_gain` into both
   places. (Driving, not pushing: the motor is sensorless, so the VESC counts turns only when it drives it.)
   Sensorless motors can stutter when starting from a stop in speed mode; if it does, say so and we switch
   the base to duty-cycle control like DonkeyCar.
5. **Steering angle**: drive a slow full-left circle; measure the circle's diameter D (rear wheel track)
   and the wheelbase L. Full-lock angle = atan(2L / D). Set
   `steering_angle_to_servo_gain = -0.4 / angle` and `max_steer = angle` (both in car.yaml) and the
   steering `scale` in joy.yaml.
6. **Measure for later** (camera geometry for features 2, 3, 5, 6; the camera's frames are not yet attached to `base_link`): wheelbase; rear axle → camera lens
   (forward, sideways); lens height above the floor; camera tilt down (degrees).
