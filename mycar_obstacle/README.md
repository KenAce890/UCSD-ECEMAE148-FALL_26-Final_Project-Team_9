# mycar_obstacle: CNN driving + obstacle avoidance with the OAK-D Pro W

A copy of `mycar/` with obstacle avoidance added. `mycar/` is unchanged, so the
required laps still run from there.

## How it works

```
OAK-D Pro W (runs on the camera's own chip)
  color camera --> obstacle model (obstacle_model/*.blob: obstacle / person / racetrack)
  2 mono cameras + IR dots --> stereo depth (aligned to the color image)
        |  USB
        v
Jetson Nano, donkeycar (manage.py drive)
  OakDPerception  -> cam/image_array (160x100 for the CNN), cam/depth_array, obstacles/dets
  CNN pilot       -> pilot/angle, pilot/throttle          (follows the lines, as in mycar/)
  ObstacleAvoid   -> pilot/angle, pilot/throttle          (changes them only if something is in the path)
  DriveMode -> VESC
```

- **Distance:** the 30th-percentile depth inside each object's mask (its near face).
- **In the path:** the object overlaps the strip the car will sweep (`OBSTACLE_PATH_HALF_WIDTH_M`
  each side), which bends with the CNN's steering, up to `OBSTACLE_LOOKAHEAD_M` ahead. Objects
  that don't touch the track only count when they are closer than about `OBSTACLE_STOP_M`.
- **Reaction (obstacles):** steers around from `OBSTACLE_AVOID_M` (2.5 ft) by aiming at a point
  beside the obstacle on the side with more open track; slows from `OBSTACLE_SLOW_M` (1.5 ft); stops
  at `OBSTACLE_STOP_M` (6 in) only if it would hit the car's body (`OBSTACLE_CAR_HALF_WIDTH_M`).
- **Back-up:** after a stop, it reverses along the path it just drove (it replays its own recent
  steering, so it backs over ground it has just covered: the camera can't see behind) until the
  obstacle is `OBSTACLE_BACKUP_TO_M` (1.5 ft) away, then tries again, aiming wider. After
  `OBSTACLE_BACKUP_TRIES` tries it stays stopped until the path has been clear for `OBSTACLE_RESUME_S`.
- **People:** slows from `OBSTACLE_PERSON_SLOW_M` (2 ft), stops at `OBSTACLE_PERSON_STOP_M` (1 ft),
  never steers around them or backs up, and cancels a back-up if someone steps in front.
- **Objects too close for stereo** (they fill the bottom of the frame but have no depth) count as 0.10 m (closer than the stop distance).
- **Manual (user) mode** is never changed.

All settings are at the end of `myconfig.py`. `OBSTACLE_AVOID = False` makes it behave exactly like `mycar/`.

## Run

```bash
cd mycar_obstacle
python manage.py drive --model ../mycar/models/mypilot.tflite --type tflite_linear
```

- Live obstacle view (detections, distances, depth, path state): `http://<car-ip>:8890`
- The terminal prints each change: `[obstacle] slow obstacle 1.20m steer LEFT (pilot ... -> ...)`

## First tests (wheels off the ground first)

1. **Wheels up, user mode:** open the live view, walk a cone toward the camera, and check the
   distances against a tape measure (0.5, 1, 2 m).
2. **Wheels up, autopilot:** put a cone ahead and watch the terminal: slow, then steer, then STOP.
3. **On the ground, low speed** (`AI_THROTTLE_MULT` or `VESC_MAX_SPEED_PERCENT` low): one cone in
   the lane on a straight. Then on a curve. Then a person standing on the track (must stop).
4. Tune `OBSTACLE_PATH_HALF_WIDTH_M` (measure the car), `OBSTACLE_STEER_GAIN`, and the distances.
   If it swerves the wrong way, check the steering sign (`-1` must be left).

## Notes

- The CNN's image now comes from a 640x400 frame averaged down to 160x100, not the camera's own
  1/8 downscale. It's the same full view; check the CNN still drives the same. If not, record a
  few laps with this folder and retrain.
- The model sees the full 1280x800 view at 416x256. Files and training details:
  `obstacle_model/robocar26_yolo11n_seg_256x416.blob` (YOLO11n-seg, 3 classes).
- This folder needs `depthai` 2.33 like `mycar/`, and an OAK-D Pro (the IR projector is skipped on a Lite).
