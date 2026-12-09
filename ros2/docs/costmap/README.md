# Costmap reference pictures

What the local costmap (`/costmap/local`, robocar26_navigation costmap_node) should look like near the
courtyard U-turn, and what it looked like at night on 2026-12-08 when the turn's paint wasn't detected.
Drawn with the costmap node's own rules (100 wall, 99 = car's center can't go, 98->0 ramp, 70 off the track,
-1 unknown), the car's size from robot.yaml (27.9 cm wide, margin 0.10 m, ramp 0.25 m) and the 1.13 m track.
Colors match the car's live view (`http://<car>:8891`).

- `costmap_topdown.png`: from above, plus the cost across the straight.
- `costmap_pov.png`: from the car's camera (0.237 m up, 0.044 rad down). Simplified: a 110 deg pinhole view,
  the real lens is wider with distortion.

These are schematics, not recordings. Redraw after changing margin_m / cost_decay_m / the car's size:
`python3 costmap_topdown.py`, `python3 costmap_pov.py` (numpy, opencv-python, matplotlib).
