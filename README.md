# ECE-MAE148 - Fall26 Team-9
Documenting Code and Design of Team 9 for Building Autonomous Vehicle for ECE/MAE148 F26 @ UCSD

## Car software

**Architecture and pipelines (PDF):** [docs/Team9_Architecture_and_Pipelines.pdf](docs/Team9_Architecture_and_Pipelines.pdf)
(source and diagrams in `docs/architecture/`, rebuild with `docs/architecture/build.sh`).

Simulators and obstacle-avoidance files: see **[SIMULATION.md](SIMULATION.md)**.

Donkeycar 5.4 car folders for a Raspberry Pi 5 car with a VESC motor controller,
OAK-D Pro W camera (OAK-D Lite also works) and Logitech F710 gamepad.

| Folder | What it is | Run |
|---|---|---|
| `mycar/` | Main car: manual driving, data recording, driving trained models | `python manage.py drive [--model models/mypilot.tflite --type tflite_linear]` |
| `mycar_cv/` | Follows the yellow center line with OpenCV (no training) | `python manage.py drive`, then Start |
| `mycar_claude/` | Claude drives in short, self-expiring steps; or, with `--model`, the CNN drives and Claude supervises (go/stop/speed) | `python manage.py drive [--model ../mycar/models/mypilot.tflite --type tflite_linear]`, then Start; Claude uses `claude_drive.py` |
| `mycar_obstacle/` | Jetson Nano + OAK-D Pro W car (`~/robocar/mycar_prow` copy) plus obstacle avoidance: an obstacle model and stereo depth on the camera; steers around, slows, stops and backs up for obstacles in the path (see its README) | `python manage.py drive [--model models/prow.tflite --type tflite_linear]` |
| `ros2/` | New ROS 2 stack for the Jetson car, built feature by feature (all 8 features built and tested in simulation + on the bench: safety gate, OAK camera with the obstacle model, obstacle limits, EKF, RTAB-Map SLAM, line costmap, MPC planner, lap-by-lap splat data; not yet driven autonomously on the real car; see its README) | on the Jetson: `cd ~/t7/ros2_ws && ./robocar26.sh car usb:=2` |
| `mycar_sim/` | DonkeyCar driving the Unity splat sim of the courtyard; records tubs in the real car's format (see its README) | `python manage.py drive` |
| `unity/` | The DonkeyCar Unity sim (sdsandbox) on Unity 6 with the courtyard Gaussian splat as the track, and **how to make a game from a splat** | see `unity/README.md` |
| `splat/` | Pipeline for the metric Gaussian splats of the track used by both sims | see `splat/README.md` |

Notes:
- `my_joystick.py` maps the F710 in DirectInput (D) mode (`CONTROLLER_TYPE = 'custom'`).
- `mycar/vesc_calibrate.py` sets servo position and duty cycle interactively (wheels off the ground).
- The VESC must be configured FOC **sensorless**; the motor has no hall sensor cable.
- The OAK-D needs `depthai` 2.33 (2.21 returns blank frames on the Lite) and the Pi 5's
  `usb_max_current_enable=1`.
- Camera: the patched OAK-D part (see `donkeycar-patches/`) reads which sensors the camera
  has and picks resolutions they support, so the OAK-D Pro W and the OAK-D Lite both work.
  `mycar/` is set to 160x100 for the Pro W's 16:10 sensor; `mycar_cv/` and `mycar_claude/`
  keep their 4:3 sizes so their pixel-row tuning still applies (the Pro W image is
  stretched a little vertically to fit).
- Models and line-follower tuning made with the OAK-D Lite don't carry over to the
  Pro W (much wider view, different colors): record new data and retrain.
- The OAK-D Pro W draws more current than the Lite: use the 27 W Pi 5 supply and a blue
  USB 3 port.
- `data/`, `models/` and `logs/` are not tracked.
- `donkeycar-patches/` has fixes the car needs on top of donkeycar 5.4.0; see its README.
