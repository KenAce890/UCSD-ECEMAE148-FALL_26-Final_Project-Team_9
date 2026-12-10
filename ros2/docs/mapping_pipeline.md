# Robocar26: driving, mapping and splatting pipeline

How the car drives itself around the courtyard track, how it records what it sees, and how a drive is turned into a
3D Gaussian splat and a map of the track afterwards. State as of 2026-12-10.

**In one line:** the car drives on a live, camera-built costmap and records everything. VIGS splats live while it
drives. After the drive, RTAB-Map finds where the car revisited places and works out the EKF's drift. With that drift
removed, the recording is splatted again and every costmap is laid onto one map of the track.

```mermaid
flowchart LR
  subgraph CAR["On the car, while driving (ROS domain 26)"]
    CAM[OAK camera<br/>RGB + depth + IMU<br/>YOLO seg on chip] --> OBS[obstacle_node]
    CAM --> CM[costmap_node]
    OBS --> CM
    CAM --> VO[cuVSLAM VO]
    VO --> EKF[EKF<br/>odom -> base_link]
    WHEEL[VESC wheel odom] --> EKF
    IMU[IMU gyro] --> EKF
    EKF --> CM
    CM --> PL[planner_node MPC]
    PL --> GATE[drive_gate]
    RADIO[RadioMaster BLE<br/>e-stop, mode] --> GATE
    GATE --> VESC[VESC motor + servo]
    EKF --> VIGS[VIGS live splat]
    CAM --> VIGS
    CAM & EKF & OBS & PL --> REC[(recording<br/>MCAP on the T7)]
  end
  subgraph POST["After the drive, on the Nano (ROS domain 27)"]
    REC --> RTAB[RTAB-Map offline<br/>loop closure]
    RTAB --> CORR[corrections<br/>map -> odom over time]
    REC --> VIGS2[VIGS again<br/>loop-closed poses]
    CORR --> VIGS2
    REC --> CMR[costmap replay]
    CMR --> MOS[costmap map<br/>of the track]
    CORR --> MOS
  end
  VIGS --> SPL1[(live splat)]
  VIGS2 --> SPL2[(loop-closed splat)]
```

## Hardware

| Part | Role |
|---|---|
| Jetson Orin Nano 8 GB (7.5 GB usable) | Everything: driving stack, VIGS, post-drive processing. 8 GB swap file on the T7. |
| OAK-D camera | RGB 640 × 400 (sensor 1280 × 800), aligned stereo depth, IMU; runs the YOLO11n-seg model (416 × 256) on its own chip |
| VESC | Motor and steering servo; wheel odometry and battery voltage (`/sensors/core`) |
| RadioMaster Pocket (ExpressLRS, Bluetooth joystick) | SA = e-stop (latched; flip away to resume), SC = mode (middle = stop, away = AUTO, toward = manual) |
| Samsung T7 SSD at `/mnt/t7/robocar` (`/data` in the containers) | Recordings, splats, post-drive results, models. Nothing large goes on the Jetson's SD card. |

Car footprint 0.483 × 0.279 m; `base_link` is at the rear axle.

## 1. Driving stack (live)

Container `robocar26`, ROS 2 Jazzy, started by `./robocar26.sh` and `ros2 launch robocar26_bringup car.launch.py ble:=true`.

| Stage | Node | In → out | Notes |
|---|---|---|---|
| Camera + model | `oak_node` | → `/oak/rgb/image_raw`, `/oak/stereo/image_raw`, `/oak/imu/data`, `/oak/nn/detections`, `/oak/nn/instances`, `/oak/nn/classes` | Classes: racetrack, obstacle, person. Instance image: pixel = object number. ~11–18 Hz model output. |
| Obstacles | `obstacle_node` | detections + instances + depth → `/obstacles/detections` (3D, base_link), `/obstacles/nearest`, `/obstacles/state` | Fits the floor; a point counts if it stands 0.08–0.60 m above it (higher allowance further away). An obstacle is on the track and within 2 m of its edge. |
| Position | cuVSLAM VO + `ekf_inputs` + robot_localization EKF | VO, wheel odometry, gyro → `/odometry/filtered`, TF `odom → base_link` | Gyro bias measured at every start. RTAB-Map is **off** while driving: it starved the costmap of CPU. |
| Costmap | `costmap_node` | camera, model masks, obstacles, EKF → `/costmap/local`, `/costmap/walls`, `/costmap/status` | 160 × 160 cells of 5 cm (8 × 8 m) around the car, ~5 Hz. Layers: white lines (lethal walls), obstacles (+5 cm margin), off-track (cost 70, from the model's track mask), virtual lines from the yellow centre dashes. |
| Planner | `planner_node` | costmap + EKF → `/planner/path`, `/planner/state`, `/drive_auto` | MPC inside a corridor between the lines; 0.3–0.8 m/s. Stops before a blocking line; creeps past an obstacle only when the obstacle itself is the block; backs up 0.97 m when stuck or when the lines are lost. |
| Gate | `drive_gate` | planner + radio → `/ackermann_cmd` → VESC | ~50 Hz. Latched e-stop; radio silent = stop. |

**Recording:** `/ws/record.sh` writes MCAP to `/data/bags/<date_time>/` (~40 MB/s). It records camera, depth, IMU,
model output, obstacles, odometry, planner, commands and TF. For obstacle videos, add
`/costmap/local /planner/corridor /obstacles/detections`.

## 2. Live splat (VIGS)

Container `robocar26-vigs` (2.2 GB memory cap), started by `./robocar26.sh vigs`. VIGS-Fusion, patched by
`docker/vigs/patch_vigs.py` (build with `VIGS_JOBS=1`, or the Nano freezes):

- **Camera pose from TF**, not VIGS's own tracking. `pose_frame` is `odom` (EKF) live, or `map` after the drive.
- **Input:** RGB + depth at 320 × 200 (`downsample`). People are masked out with the model's classes.
- **Keyframes:** a new one when covisibility drops below 0.6. A **sliding window** of 600: the oldest keyframe leaves,
  its Gaussians stay. (Before this fix, pruning ran every frame once the budget was full and the map shrank by 85%.)
- **Pruning:** faint, thin or tiny Gaussians; anything more than 3 m from the car or outside −0.6 to 2.3 m height.
- **Output** in `/mnt/t7/robocar/splats/vigs/<run>/`: `latest.ply` every 30 s, `lap_N.ply` at each lap, `.splat.gz`
  copies at stop. Give it ~3 minutes of polishing after parking before stopping.

## 3. After the drive: loop closure and a second splat

`tools/postdrive/postdrive_splat.sh <recording>`. Runs on the Nano with the driving stack stopped, on ROS domain 27,
and stops only its own processes. A 10-minute drive takes ~33 minutes.

```mermaid
sequenceDiagram
  participant B as recording (MCAP)
  participant R as RTAB-Map (rgbd_sync + rtabmap)
  participant C as rtabmap_corrections.py
  participant T as corr_tf_pub.py
  participant V as VIGS (pose_frame:=map)
  B->>R: 1. play at half speed: RGB, depth, camera info, TF
  R->>C: 2a. final optimised graph (get_map_data)
  Note over R: stop: database saved
  C->>C: 2b. per keyframe: stamp + EKF pose from the database<br/>correction = optimised pose × EKF pose⁻¹
  B->>V: 3. play again: RGB, depth, IMU, classes, TF
  B->>T: each odom → base_link
  T->>V: map → odom at the same stamp (interpolated correction)
```

1. **RTAB-Map over the recording**, half speed, fresh database (`slam.yaml`: 2D, 2 Hz detection). It recognises places
   from earlier laps (loop closures) and optimises its graph so the laps agree.
2. **Corrections.** `rtabmap_corrections.py graph` asks the running node for the optimised graph. After the node stops
   and saves, `rtabmap_corrections.py corr` reads each keyframe's stamp and EKF pose from the database's `Node` table.
   It writes `corrections.json`: per keyframe, the 2D map → odom transform (x, y, yaw) that moves the EKF's pose onto
   the loop-closed one.
3. **VIGS again** over the same recording with `pose_frame:=map`. `corr_tf_pub.py` publishes map → odom for every
   recorded odom → base_link, so VIGS sees the EKF's smooth motion with the drift taken out.

Results go to `/mnt/t7/robocar/postdrive/<recording>/` (database, graph, corrections, logs) and
`/mnt/t7/robocar/splats/postdrive/<recording>/` (the splat).

**First result** (4-lap drive `20261209_233502`, 2 laps each direction): 963 keyframes and 734 loop closures. The EKF
had drifted steadily, about 3.5° of heading per minute: 0.7 m / 5° after 2 minutes, 4.0 m / 35° after 10 minutes.
The loop-closed splat stacks the four laps into one band (8 m wide instead of 13 m), and the yellow centre dashes line
up across laps. Earlier lap-to-lap line comparisons on short drives had suggested only ~10 cm per lap; they
underestimated the drift.

## 4. After the drive: a map of the track from the costmaps

`tools/mapping/`. The costmap already turns every camera frame into white lines, track and off-track cells in metres.
Laid on top of each other with loop-closed positions, these give a sharp 2D map of the whole track. There are no
splat floaters and no streaks.

1. `costmap_replay.sh <recording> <name>` replays the recording through `obstacle_node` + `costmap_node` on domain 27.
   `costmap_log.py` saves every 0.5 s: the local costmap, the walls grid and the EKF pose (`costmap_<name>.npz`).
2. `costmap_mosaic.py costmap_<name>.npz corrections.json out.png` moves each costmap into the loop-closed frame
   (map → odom at its time). It keeps only cells within 2.5 m of the car (fresh views), and counts per 5 cm cell how
   often it was a line, track or off-track. It draws the map with and without the correction, side by side.

Status: first run in progress on the 4-lap drive.

## 5. Looking at the results

| Tool | What it makes |
|---|---|
| `tools/video/bag_video.py <recording> out.mp4` | Drive video: camera with each object outlined (polygon), class, confidence and distance, next to the recorded costmap (car up) with the planner path and state. Needs `/costmap/local` in the recording. |
| `tools/splat_viewer/index.html` | Browser splat viewer (WebGL 2): `.ply`, `.splat`, `.splat.gz`; orbit, top-down, height cut, two splats side by side with one camera. |
| `tools/mapping/ground_render.py out.png a.ply "A" b.ply "B"` | Top-down picture of just the ground Gaussians: fitted ground plane ±7 cm, solid, under 15 cm, isolated specks removed. |

## Folders on the T7 (`/mnt/t7/robocar`)

| Folder | Contents |
|---|---|
| `bags/<date_time>/` | Recordings (MCAP + metadata). Protected ones are read-only and listed in `keep/`. |
| `splats/vigs/<run>/` | Live splats |
| `splats/postdrive/<recording>/` | Loop-closed splats |
| `postdrive/<recording>/` | RTAB-Map database, graph, corrections, logs |
| `checks/` | Replay and test scripts, logs, videos |
| `keep/` | Links to runs that must not be deleted (2-lap run, 4-lap run, obstacle runs) |
| `handoff/` | Notes and pictures for the PC (Isaac Sim) side |

## Known limits and next steps

- **Splat sharpness:** night footage, and VIGS sees 320 × 200. Next: a daytime drive; feed VIGS 640 × 400 in the
  post-drive pass (no live cost).
- **Ground streaks:** the camera is ~15 cm above the ground, so Gaussians stretch along the viewing direction.
  The costmap map (section 4) or a camera mosaic is the sharper way to picture the track surface.
- **Live drift:** ~3.5°/min of heading. RTAB-Map cannot run live alongside the costmap on the Nano. The post-drive
  pass fixes the splat and the map, not the live driving (which works from the local costmap and does not need a
  global map).
