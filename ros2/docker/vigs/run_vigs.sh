#!/bin/bash
# One VIGS-Fusion run on the car (started by ./robocar26.sh vigs, inside the robocar26-vigs container).
# Every run gets its own folder on the T7 (/data = /mnt/t7/robocar), so a splat made somewhere else never
# overwrites the last one; when VIGS stops, its PLYs are packed to .splat.gz next to them. Nothing stays on
# the Jetson's SD card, and the container exits (--rm), which frees its RAM and GPU memory for the next splat.
OUT=/data/splats/vigs/$(date +%Y%m%d_%H%M%S)
for a in "$@"; do case $a in save_dir:=*) OUT=${a#save_dir:=} ;; esac; done
mkdir -p "$OUT"
echo "splats go to the T7: ${OUT/#\/data//mnt/t7/robocar}"

set -m                                          # job control: the background launch keeps SIGINT (not ignored)
ros2 launch /ws/docker/vigs/vigs_car.launch.py save_dir:="$OUT" "$@" &
pid=$!
trap 'kill -INT $pid 2>/dev/null' INT TERM     # Ctrl+C / docker stop -> VIGS saves latest.ply and exits
wait $pid
while kill -0 $pid 2>/dev/null; do wait $pid; done   # a signal ends the first wait early: wait for the save

for p in "$OUT"/*.ply; do
  [ -e "$p" ] && python3 /ws/pc/splat_pack.py "$p"
done
chown -R "$(stat -c %u:%g /data)" "$OUT"; chown "$(stat -c %u:%g /data)" "$(dirname "$OUT")"         # the container is root: give it back to the T7's owner (jetson)
echo "final splat on the T7: ${OUT/#\/data//mnt/t7/robocar}"
ls -la "$OUT"
