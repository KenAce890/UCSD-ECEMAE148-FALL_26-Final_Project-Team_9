# mycar_obstacle: OAK-D Pro W car + obstacle avoidance (Jetson Nano)

A copy of the Nano's car folder `~/robocar/mycar_prow` (OAK-D Pro W camera part, 160x100 RGB tub,
`CROP`, F710 in X mode, VESC, splat capture), with obstacle detection and avoidance added.
`mycar_prow` itself is unchanged. `OBSTACLE_AVOID = False` in `myconfig.py` makes this folder
behave exactly like `mycar_prow`.

## How it works

```
OAK-D Pro W (on the camera's own chip)
  color 1280x800 --> 416x256 --> obstacle model (obstacle_model/*.blob: obstacle / person / racetrack)
  2 mono cameras --> stereo depth, aligned to color and paired with each color frame (oak_prow.py)
        |  USB 3
        v
Jetson Nano, donkeycar 5.4 (~/env)
  OakDProW + model  -> cam/image_array (160x100 RGB), cam/depth_array, obstacles/dets
  CNN pilot         -> pilot/angle, pilot/throttle        (follows the lines)
  ObstacleAvoid     -> pilot/angle, pilot/throttle        (changes them only if something is in the path)
  ManualAssist      -> user/throttle                      (gamepad driving: slow/stop only)
  DriveMode -> VESC
```

- **Distance:** the 30th-percentile stereo depth inside each object's mask (its near face), minus
  `OBSTACLE_CAMERA_TO_FRONT_M` (5 in): all distances are from the front bumper.
- **In the path:** overlaps the strip the car sweeps (`OBSTACLE_PATH_HALF_WIDTH_M` each side),
  which bends with the steering, up to `OBSTACLE_LOOKAHEAD_M` ahead. Objects that don't touch the
  track only count when very close.
- **Obstacles (autopilot):** steers around from 2.5 ft by aiming at a point beside the obstacle on
  the side with more open track; slows from 1.5 ft; stops at 6 in only if it would hit the car's
  body (`OBSTACLE_CAR_HALF_WIDTH_M`).
- **Back-up:** after a stop it reverses along the path it just drove (it replays its own recent
  steering; the camera can't see behind) until the obstacle is 1.5 ft away, then tries again,
  aiming wider. After `OBSTACLE_BACKUP_TRIES` tries it waits for the path to clear.
- **People:** slows from 2 ft, stops at 1 ft, never steers around them or backs up, and cancels a
  back-up if someone steps in front.
- **Manual driving** (`OBSTACLE_ASSIST_MANUAL = True`): the same slow/stop distances on your forward
  throttle; never steers, never blocks reverse.

All settings are at the end of `myconfig.py`.

## Run (on the Nano)

```bash
source ~/env/bin/activate
cd ~/ECE-MAE148---Fall-2026---Team-9/mycar_obstacle
python manage.py drive                                                    # gamepad driving
python manage.py drive --model models/prow.tflite --type tflite_linear     # CNN driving
```

- **Live window on your laptop** (masks, distances from the bumper, depth, the car's decision):
  ```bash
  pip install opencv-python numpy          # once
  python obstacle_viewer.py                # car at 100.117.204.168; or: python obstacle_viewer.py <nano-ip>
  ```
  Keys: `q` quit, `s` snapshot, `r` record a video, `+`/`-` size (saved in `viewer_captures/`).
  It only watches, and reconnects by itself when the car restarts. A browser at
  `http://<nano-ip>:8890` shows the same picture; `http://<nano-ip>:8890/dets` gives the numbers.
- The terminal prints each change: `[obstacle] slow obstacle 0.40m steer LEFT (pilot ... -> ...)`
- At night set `OAKDPROW_IR_DOTS = 0.5` for better depth.
- Only one program can use the OAK: stop `run_oakd_splat_nav_v2.py`, `record_oakd.py` or `mycar_prow` first.

## First tests

1. **Wheels off the ground, gamepad:** open the live view; put a cone 30, 18 and 6 in from the
   bumper (tape measure) and check the distances shown. Hold throttle: the wheels should slow at
   18 in and stop at 6 in. Pull back: reverse still works.
2. **On the ground, gamepad, slow:** drive at a cone; the car should brake by itself at 6 in.
   Then a person standing on the track: it should stop at 1 ft.
3. **Autopilot** (needs a trained CNN, see below), low speed: one cone in the lane on a straight,
   then on a curve. If it swerves the wrong way, check the steering sign (-1 must be left).

## CNN model

There is no trained model on the Nano yet. Train one from the Pro W tubs as in `mycar_prow`:
`donkey train --tub data --model models/prow.h5 --type linear`, then convert/copy
`prow.tflite` into `models/`.

## Files

| File | From | Purpose |
|---|---|---|
| `oak_prow.py` | `mycar_prow` + 1 line | camera part; also keeps the 640x400 depth for the obstacle model |
| `manage.py` | `mycar_prow` + marked `OBSTACLE AVOID` blocks | adds the model to the camera, ObstacleAvoid, ManualAssist |
| `myconfig.py` | `mycar_prow` + `OBSTACLE_*` settings at the end | |
| `obstacle_avoid.py` | new | model decoding, distances, avoidance, back-up, manual assist, live view |
| `obstacle_viewer.py` | new | live window on your laptop: masks, distances, depth, decision |
| `obstacle_model/robocar26_yolo11n_seg_256x416.blob` | new | YOLO11n-seg, 3 classes, compiled for the OAK (6 shaves) |
| `config.py`, `check_crop.py`, `prep_splat.py`, others | `mycar_prow` / `mycar`, unchanged | |
