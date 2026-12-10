#!/bin/bash
# robocar26 workspace for the sim, in the Ubuntu-24.04 distro (user cngamer):
#   ~/team9            working clone of the team repo (branch obstacle-avoid), LF line endings
#   ~/sim_ws/src       symlinks to the robocar26 packages + ackermann_mux (f1tenth, foxy-devel) from source
set -e
source /opt/ros/jazzy/setup.bash
cd ~
[ -d team9 ] || git clone -b obstacle-avoid https://github.com/lililen/ECE-MAE148---Fall-2026---Team-9 team9
mkdir -p sim_ws/src && cd sim_ws/src
for p in robocar26_bringup robocar26_perception robocar26_navigation robocar26_localization robocar26_mapping; do
  ln -sfn ~/team9/ros2/src/$p $p; done
[ -d ackermann_mux ] || git clone -b foxy-devel https://github.com/f1tenth/ackermann_mux
cd ~/sim_ws
echo "== build  $(date +%T)"
colcon build --symlink-install --packages-select ackermann_mux robocar26_bringup robocar26_perception \
  robocar26_navigation robocar26_localization robocar26_mapping 2>&1 | tail -n 15
source install/local_setup.bash
ros2 pkg executables | grep -E "robocar26|ackermann_mux"
echo "== WS_SETUP_DONE  $(date +%T)"
