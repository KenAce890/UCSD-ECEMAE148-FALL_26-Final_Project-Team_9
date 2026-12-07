#!/usr/bin/env bash
# Trains a Gaussian splat for every finished lap the car recorded (lap by lap, never in the car's control loop).
#   ./train_laps.sh /data/robocar26/20261206_181500        (a run folder copied from the car's /mnt/t7/robocar/splats)
# Needs nerfstudio (pip install nerfstudio; CUDA GPU). Each lap_N/ holds every keyframe up to lap N, so later laps
# give fuller splats. Waits for new laps until Ctrl+C. Output: <run>/lap_N/splat.ply (+ nerfstudio outputs/).
set -euo pipefail
RUN=${1:?run folder}
ITERS=${ITERS:-7000}
while true; do
  for LAP in $(ls -d "$RUN"/lap_* 2>/dev/null | sort -V); do
    [ -f "$LAP/transforms.json" ] && [ ! -f "$LAP/splat.ply" ] || continue
    echo "== training $LAP ($(python3 -c "import json;print(len(json.load(open('$LAP/transforms.json'))['frames']))" ) keyframes)"
    ns-train splatfacto --data "$LAP" --output-dir "$LAP/outputs" --max-num-iterations "$ITERS" \
      --viewer.quit-on-train-completion True nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False
    CFG=$(ls -t "$LAP"/outputs/*/splatfacto/*/config.yml | head -1)
    ns-export gaussian-splat --load-config "$CFG" --output-dir "$LAP/export"
    cp "$LAP/export/splat.ply" "$LAP/splat.ply"
    echo "== $LAP/splat.ply"
  done
  sleep 10
done
