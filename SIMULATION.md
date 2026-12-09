# Simulation and obstacle avoidance: where everything is

## Simulators

| Simulator | Folder | What it is for | Docs |
|---|---|---|---|
| **Isaac Sim 6.2** closed loop | `ros2/pc/isaac/` | The full ROS 2 stack (obstacle node, EKF, costmap, planner, mux, gate) drives a sim car around a Gaussian splat of the courtyard, with splat cones and chairs and animated people. Used to test planner and line-finder changes before track sessions. | `ros2/pc/ISAAC_SIM.md` |
| **Unity / DonkeyCar sim** (sdsandbox + splats) | `unity/`, `mycar_sim/` | The same courtyard splat as a drivable Unity game. DonkeyCar connects to it and records tubs in the real car's format. | `unity/README.md` (includes **how to make a game from a splat**), `mycar_sim/README.md` |
| 2D Python sims | `ros2/tests/` (`simworld.py`, `*_sim_check.py`) | Fast checks of each ROS 2 feature (EKF, SLAM, mapping, perception, navigation) without a renderer | `ros2/README.md` |
| Splat pipeline | `splat/` | Builds the metric splats both 3D sims use, from car bags, OAK frames and phone videos | `splat/README.md` |

## Isaac Sim files

- `ros2/pc/isaac/`: the car (`robocar_isaac.py`), stack launch, lap runner, people, synthetic data, experiment
  runner. The table is in `ros2/pc/ISAAC_SIM.md`.
- `ros2/pc/isaac/usd/`: the scene files (`sim_scene_combo.usda` is the default). They sublayer the big `.usdc`
  splats listed below, which must sit next to them.
- `ros2/pc/isaac/tools/`: scene building (`build_track_scene.py`, `convert_ply.py`, `filter_swept.py`), obstacle
  splats (`object_prep.sh` → `object_train.sh` → `crop_object.py` → `add_objects.py`), phone-video track
  (`track_combo_*.sh`, `combo_align.py`), people (`get_people.sh`, `retarget_bake.py`), metrics and videos.
- `ros2/pc/isaac/tools/debug/`: one-off probes (USD joints, materials, DDS / RMW checks).
- `ros2/pc/isaac/setup/`: ROS 2 Jazzy install and `~/sim_ws` workspace in the Ubuntu 24.04 WSL distro.
- `ros2/pc/sim_env.sh`: environment for the sim. **Domain 42**, never 26 (26 is the real car's).

## Obstacle avoidance files

| Where | What |
|---|---|
| `mycar_obstacle/` | DonkeyCar version for the Jetson Nano + OAK-D Pro W: `obstacle_avoid.py` (steer around, slow, stop, back up), `oak_prow.py` (model + stereo depth on the camera), `obstacle_viewer.py`, the model blob in `obstacle_model/`. README explains the logic and the settings. |
| `ros2/src/robocar26_perception/robocar26_perception/obstacle_node.py`, `yolo_seg.py` | ROS 2 obstacle detection: model output + depth → obstacles in the path |
| `ros2/src/robocar26_navigation/robocar26_navigation/costmap_node.py`, `planner_node.py`, `linefind.py` | costmap with lines and obstacles; MPC planner with backing up (`backup_full_distance`, `retrace_min_m`) and virtual lines |
| `ros2/src/robocar26_bringup/robocar26_bringup/drive_gate.py` | safety gate (speed / steering caps) |
| `ros2/src/*/config/navigation.yaml`, `perception.yaml` | the settings the sim tunes |
| `ros2/pc/nn_sim.py` + `ros2/pc/models/robocar26_yolo11n_seg_256x416.onnx` | the OAK's obstacle model run on the PC for the sim (same network as the blob) |
| `ros2/pc/isaac/synth.py`, `tools/make_yolo_labels.py`, `tools/nn_frames.py` | synthetic training frames with exact labels, for fine-tuning the obstacle model |
| `ros2/pc/isaac/people.py` | people crossing the track in the sim (the model labels them person) |
| `ros2/tools/nn_replay.py`, `ros2/tests/gate_check.py`, `ros2/docs/costmap/` | model replay on bags, gate test, costmap pictures |

Real obstacle sizes used to scale the splats: cones 6x6 in base, 9 in tall; chairs 21x21 in, 30 in tall;
robocar 11 x 19 in.

## Files not in git (too big): download from the release

GitHub refuses files over 100 MB, and these would make every clone hundreds of MB. They are on the team PC
(`C:\Users\cngam\...`). The splats and videos are also on the T7.

| File | Size | PC location | Needed by |
|---|---|---|---|
| `track_splat_metric.ply` (dataset1) | 67 MB | `dataset1_splat_model\` | Unity `dataset1` (rename to `dataset1_splat_metric.ply`), Isaac rebuild |
| `track_splat_metric.ply` (track2) | 118 MB | `track2_splat_model\` | Unity `track2` |
| `track_splat_metric.ply` (track_combo, tone-matched) | 52 MB | `track_combo_splat_model\tonematched\` | Isaac rebuild |
| `track_combo_splat_swept.usdc`, `track_dataset1_splat*.usdc` | 52-67 MB each | `isaac_assets\usd\` | Isaac scenes (`ros2/pc/isaac/usd/*.usda`) |
| `cone_*_splat.usdc`, `chair_*_splat.usdc`, `robocar_splat.usdc` | 2-21 MB each | `isaac_assets\usd\` | Isaac obstacles |
| People characters and animations | 260 MB | `isaac_assets\people\` | `--people` (rebuild with `tools/get_people.sh` + `retarget_bake.py`) |
| Phone videos of the track and objects | 1.5 GB | `isaac_assets\videos\`, T7 `/mnt/t7/robocar/` | rebuilding object / combo splats |
| Built Unity sim (`donkey_sim.exe` + data) | 860 MB | `Downloads\DonkeycarSim\` | `mycar_sim` (`DONKEY_SIM_PATH`) |
| Isaac Sim 6.2.0 | 10.5 GB zip | `C:\isaacsim` | the Isaac sim |

**Download:** the splats (`.ply`), all Isaac scenes (`isaac_usd.zip`) and the built Unity sim (`robocar_splat_sim_windows.zip`) are in the GitHub Release [sim-assets-2026-12-09](https://github.com/lililen/ECE-MAE148---Fall-2026---Team-9/releases/tag/sim-assets-2026-12-09). Its notes say where each file goes. Not uploaded: Isaac people, the phone videos, Isaac Sim itself.
