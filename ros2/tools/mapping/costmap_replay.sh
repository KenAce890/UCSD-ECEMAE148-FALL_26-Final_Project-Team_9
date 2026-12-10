#!/bin/bash
# costmap_replay.sh BAG NAME: a recorded drive through the obstacle + costmap nodes on domain 27 (safe beside a car stack);
# every 0.5 s the costmap, walls grid and EKF pose go to /data/checks/costmap_NAME.npz (costmap_log.py)
B=$1; N=$2; C=/data/checks; E="source /ws/env.sh && export ROS_DOMAIN_ID=27"
S=/ws/install; PY=$S/robocar26_perception/share/robocar26_perception/config/perception.yaml; NY=$S/robocar26_navigation/share/robocar26_navigation/config/navigation.yaml
docker exec -d robocar26 bash -c "$E && ros2 run robocar26_perception obstacle_node --ros-args -r __node:=obstacle_node --params-file $PY -p view_port:=0 -p replay_tag:=cm27 > $C/cm_perc.log 2>&1"
docker exec -d robocar26 bash -c "$E && ros2 run robocar26_navigation costmap_node --ros-args -r __node:=costmap_node --params-file $NY -p view_port:=0 -p replay_tag:=cm27 > $C/cm_nav.log 2>&1"
docker exec -d robocar26 bash -c "$E && python3 /data/checks/tfstatic_pub.py $B > /dev/null 2>&1"
sleep 12
docker exec -d robocar26 bash -c "$E && python3 /ws/tools/mapping/costmap_log.py $C/costmap_$N.npz 3600 > $C/cm_log_$N.out 2>&1"
docker exec robocar26 bash -c "$E && ros2 bag play $B --topics /tf /oak/rgb/image_raw /oak/rgb/camera_info /oak/stereo/image_raw /oak/stereo/camera_info /oak/nn/detections /oak/nn/instances /oak/nn/classes /ackermann_cmd /odometry/filtered > $C/cm_play_$N.log 2>&1"
for i in $(seq 40); do grep -q frames $C/cm_log_$N.out 2>/dev/null && break; sleep 3; done
docker exec robocar26 pkill -f "[t]fstatic_pub"; docker exec robocar26 pkill -INT -f "[c]ostmap_log"; sleep 3
docker exec robocar26 pkill -INT -f "[r]eplay_tag:=cm27"; cat $C/cm_log_$N.out
