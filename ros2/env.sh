# Sourced inside the robocar26 container: ROS 2 Jazzy + class VESC drivers + our workspace.
[ -f /root/.bashrc ] && source /root/.bashrc
source /opt/ros/jazzy/setup.bash
source /home/projects/sensor2_ws/src/vesc/install/local_setup.bash
[ -f /ws/install/local_setup.bash ] && source /ws/install/local_setup.bash
export ROS_DOMAIN_ID=26          # our own channel, so other cars on the same Wi-Fi don't mix with ours
export RCUTILS_COLORIZED_OUTPUT=1
export FASTRTPS_DEFAULT_PROFILES_FILE=/ws/fastdds.xml   # big camera frames over shared memory (see the file)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # small matrices: one math thread (the default spins one per core)
alias build='(cd /ws && colcon build) && source /ws/install/local_setup.bash'
cd /ws
