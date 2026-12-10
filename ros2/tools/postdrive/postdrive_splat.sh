#!/bin/bash
# Loop-closed VIGS splat of a recorded drive, on the Nano, after the drive (nothing here runs while driving).
#
#   ~/t7/ros2_ws/tools/postdrive/postdrive_splat.sh 20261209_230225        (a folder in /mnt/t7/robocar/bags)
#
#   1. RTAB-Map over the recording (half speed, ROS domain 27): recognises places it saw on an earlier lap and bends
#      the EKF's path so the laps line up (loop closure). Live it starved the costmap; afterwards it costs nothing.
#   2. its final graph -> the EKF's drift at every keyframe (tools/postdrive/rtabmap_corrections.py)
#   3. VIGS over the recording with the camera pose in map (EKF + those corrections, corr_tf_pub.py)
# Out: /mnt/t7/robocar/postdrive/<drive>/ (RTAB-Map database, corrections, logs) and the splat in
# /mnt/t7/robocar/splats/postdrive/<drive>/latest.ply (+ .splat.gz). Takes ~1.5x + ~1x the drive's length.
# Safe beside a running car stack: own ROS domain, no viewer ports, stops only its own (tagged) processes.
set -u
D=$1; B=/data/bags/$D; C=/data/postdrive/$D; HC=/mnt/t7/robocar/postdrive/$D
[ -d /mnt/t7/robocar/bags/$D ] || { echo "no recording /mnt/t7/robocar/bags/$D"; exit 1; }
mkdir -p $HC; rm -f $HC/rtabmap.db $HC/graph.json $HC/corrections.json
E="source /ws/env.sh && export ROS_DOMAIN_ID=27"
RL="export LD_LIBRARY_PATH=/opt/rtabmap_libs:\$LD_LIBRARY_PATH OMP_NUM_THREADS=1"
Y=/ws/install/robocar26_localization/share/robocar26_localization/config/slam.yaml
T=/ws/tools/postdrive
cd ~/t7/ros2_ws
[ docker/vigs/patch_vigs.py -nt .vigs_built ] && { echo "VIGS would rebuild first (patch_vigs.py newer than the image): stopped"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx robocar26 || ./robocar26.sh true
docker ps --format '{{.Names}}' | grep -qx robocar26-vigs && { echo "VIGS is running (live splat?): stop it first"; exit 1; }
STATIC=""; [ -f /mnt/t7/robocar/checks/tfstatic_pub.py ] && STATIC=/data/checks/tfstatic_pub.py
cleanup() { docker exec robocar26 pkill -INT -f "[r]eplay_tag:=pd27"; docker exec robocar26 pkill -f "[t]fstatic_pub.py $B"; docker exec robocar26 pkill -INT -f "[c]orr_tf_pub.py"; }
trap cleanup EXIT

echo "== 1/3 RTAB-Map over the drive, half speed ($(date +%H:%M))"
docker exec -d robocar26 bash -c "$E && $RL && ros2 run rtabmap_sync rgbd_sync --ros-args -r __ns:=/slam -r __node:=rgbd_sync --params-file $Y -r rgb/image:=/oak/rgb/image_raw -r depth/image:=/oak/stereo/image_raw -r rgb/camera_info:=/oak/rgb/camera_info -p replay_tag:=pd27 > $C/rgbd_sync.log 2>&1"
docker exec -d robocar26 bash -c "$E && $RL && ros2 run rtabmap_slam rtabmap --ros-args -r __ns:=/slam -r __node:=rtabmap --params-file $Y -p database_path:=$C/rtabmap.db -p replay_tag:=pd27 > $C/rtabmap.log 2>&1"
[ -n "$STATIC" ] && docker exec -d robocar26 bash -c "$E && python3 $STATIC $B > /dev/null 2>&1"
sleep 15
docker exec robocar26 bash -c "$E && ros2 bag play $B --rate 0.5 --topics /tf /tf_static /oak/rgb/image_raw /oak/stereo/image_raw /oak/rgb/camera_info > $C/play_rtabmap.log 2>&1"
sleep 5

echo "== 2/3 loop-closed poses ($(date +%H:%M))"
docker exec robocar26 bash -c "$E && python3 $T/rtabmap_corrections.py graph $C/graph.json" 2>&1 | grep -vE "^\[|^$"
docker exec robocar26 pkill -INT -f "[r]eplay_tag:=pd27"
for i in $(seq 60); do docker exec robocar26 pgrep -f "[r]eplay_tag:=pd27" >/dev/null || break; sleep 2; done   # rtabmap saves on exit
[ -s $HC/graph.json ] || { echo "no graph from RTAB-Map (see $HC/rtabmap.log): stopped"; exit 1; }
docker exec robocar26 bash -c "$E && python3 $T/rtabmap_corrections.py corr $C/rtabmap.db $C/graph.json $C/corrections.json" 2>&1 | grep -vE "^\[|^$"
python3 -c "import json,sys; d=json.load(open('$HC/corrections.json')); sys.exit(0 if d['corrections'] else 1)" 2>/dev/null \
  || { echo "no corrections: nothing to fix, keep the live splat"; exit 1; }

echo "== 3/3 VIGS over the drive with the loop-closed poses ($(date +%H:%M))"
OUT=/data/splats/postdrive/$D
ROS_DOMAIN_ID=27 ./robocar26.sh vigs save_dir:=$OUT pose_frame:=map > $HC/vigs.log 2>&1 &
sleep 30
docker exec -d robocar26 bash -c "$E && python3 $T/corr_tf_pub.py $C/corrections.json > $C/corr_tf_pub.log 2>&1"
sleep 3
docker exec robocar26 bash -c "$E && ros2 bag play $B --topics /tf /tf_static /oak/rgb/image_raw /oak/rgb/camera_info /oak/stereo/image_raw /oak/stereo/camera_info /oak/imu/data /oak/nn/classes > $C/play_vigs.log 2>&1"
sleep 10
docker stop -t 30 robocar26-vigs > /dev/null 2>&1; sleep 3
echo "== done ($(date +%H:%M)): $(grep -oE '\([0-9]+ Gaussians\)' $HC/vigs.log | tail -1)"
ls -la /mnt/t7/robocar/splats/postdrive/$D/ 2>/dev/null | grep -E "ply|splat"
