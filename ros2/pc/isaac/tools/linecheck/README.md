# linecheck: the stack's line finder on real frames vs the sim at the same poses

The costmap's own `linefind.py` (and `navigation.yaml`) run offline on dataset1's real night frames and on sim
renders made at the real car's poses (`robocar_isaac.py --replay`), so sim and real are compared frame by frame.

Data folder: `$LINECHECK_DATA` (default `~/sim_runs/linecheck`):

| | |
|---|---|
| `img/`, `dep/` | dataset1 frames + depth (`~/splat/data/dataset1/{images,depth}` in the main WSL distro) for s 31-35.5 + every 10th |
| `all_img/`, `all_dep/` | every 3rd dataset1 frame (track_lines_map.py) |
| `frames_s.json` | each frame's s / lateral offset on the track (select_frames.py) |

| Script | |
|---|---|
| `lfcore.py` | camera (OAK-D Pro W K + rational lens), mount, parameters from navigation.yaml, `run()` |
| `select_frames.py` | dataset1 frames -> s along the track; where the tight turns are |
| `make_poses.py S0 S1 STEP TAG` | real base_link poses for `robocar_isaac.py --replay` |
| `analyze.py real\|replay` | dashes / white lines per track zone (counts, brightness, line pixels before/after the yellow pairing) |
| `virtual_edges_check.py real\|replay` | the virtual edge from the dashes vs the real white line where both are seen |
| `track_width.py` | line center to dash center on the real frames |
| `night_calib.py` | sim night camera (`--night-contrast`, `--night-noise`) vs the real frames |
| `track_lines_map.py` | world map of the dashes and lines from every 3rd real frame -> `../../track_dataset1_lines.npz` (run_laps.py's centerline and line distance) |

Results 2026-12-08 (night, planter U-turn s 33.9-34.5): see ISAAC_SIM.md, "Night and the planter U-turn".

Paths to the PC assets (`/mnt/c/Users/cngam/isaac_assets`, `dataset1_splat_model`) are this PC's layout, like the rest of `isaac/`.
