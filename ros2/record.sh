#!/bin/bash
# Record a drive (inside the container) to /data/bags = /mnt/t7/robocar/bags on the Jetson, as MCAP.
#   ./robocar26.sh record          camera + IMU + model output + odometry + commands + TF (with the car stack running)
# The model's /oak/nn/classes + detections are recorded too (~2 MB/s): replays then have the people masks VIGS needs.
# ~40 MB/s at the USB 3 profile (2.4 GB/min); the T7 writes ~700 MB/s.
set -e
OUT=/data/bags/$(date +%Y%m%d_%H%M%S)
echo "recording to $OUT (on the Jetson: /mnt/t7/robocar/bags/$(basename $OUT)); Ctrl+C to stop"
exec ros2 bag record -s mcap -o "$OUT" --max-cache-size 268435456 \
  /oak/rgb/image_raw /oak/rgb/camera_info /oak/stereo/image_raw /oak/stereo/camera_info /oak/imu/data \
  /oak/nn/classes /oak/nn/detections /oak/nn/instances \
  /costmap/status /planner/state /planner/path /drive_auto /autonomy/enable /speed_limit /obstacles/nearest /obstacles/state \
  /odom /wheel/odom /imu/yaw /odometry/filtered /sensors/core /ackermann_cmd /drive_gate/state /estop \
  /tf /tf_static "$@"
