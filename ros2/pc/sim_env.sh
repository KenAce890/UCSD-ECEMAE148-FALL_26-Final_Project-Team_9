# Environment for the Isaac Sim car on the PC (WSL Ubuntu 24.04, ROS 2 Jazzy). Source it; don't use ../env.sh here:
# that one is the car's container and sets ROS_DOMAIN_ID=26 (the real car's channel).
# The sim runs on ROS_DOMAIN_ID=42 so nothing it publishes (camera, drive commands) can reach the car on a shared
# network. 26 only if you explicitly mean to connect to the real car: SIM_REAL_CAR=1.
source /opt/ros/jazzy/setup.bash
source ~/sim_ws/install/local_setup.bash
export ROS_DOMAIN_ID=${SIM_DOMAIN:-42}
if [ "$ROS_DOMAIN_ID" = "26" ] && [ "${SIM_REAL_CAR:-0}" != "1" ]; then
  echo "sim_env.sh: ROS_DOMAIN_ID 26 is the real car's; refusing (SIM_REAL_CAR=1 only when you mean to talk to the car)" >&2
  export ROS_DOMAIN_ID=42
fi
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/fastdds.xml   # SHM between WSL nodes, UDP to Isaac
export RCUTILS_COLORIZED_OUTPUT=1
echo "sim env: ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
