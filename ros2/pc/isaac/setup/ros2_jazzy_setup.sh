#!/bin/bash
# ROS 2 Jazzy + the packages the robocar26 stack needs, in the Ubuntu-24.04 WSL distro. Run as root:
#   wsl -d Ubuntu-24.04 -u root bash /mnt/c/Users/cngam/isaac_assets/scripts/ros2_jazzy_setup.sh
set -e
export DEBIAN_FRONTEND=noninteractive
U=cngamer
id $U >/dev/null 2>&1 || useradd -m -s /bin/bash $U
grep -q "^\[user\]" /etc/wsl.conf 2>/dev/null || printf "[user]\ndefault=$U\n" >> /etc/wsl.conf
echo "== apt base  $(date +%T)"
apt-get update -q
apt-get install -y -q software-properties-common curl gnupg lsb-release locales git python3-pip
locale-gen en_US.UTF-8 >/dev/null
add-apt-repository -y universe >/dev/null
echo "== ROS 2 apt source  $(date +%T)"
URL=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F browser_download_url \
      | grep -oE "https://[^\"]*/ros2-apt-source_[^\"]*\.$(. /etc/os-release && echo $VERSION_CODENAME)_all\.deb")
URL=${URL:-https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros2-apt-source_1.3.0.noble_all.deb}
echo "apt source: $URL"
curl -fsSL -o /tmp/ros2-apt-source.deb "$URL"
dpkg -i /tmp/ros2-apt-source.deb
apt-get update -q
echo "== ROS 2 Jazzy + stack deps  $(date +%T)"
apt-get install -y -q ros-jazzy-ros-base ros-dev-tools python3-colcon-common-extensions \
  ros-jazzy-ackermann-msgs ros-jazzy-robot-localization ros-jazzy-vision-msgs \
  ros-jazzy-visualization-msgs ros-jazzy-tf2-ros ros-jazzy-sensor-msgs-py ros-jazzy-cv-bridge \
  ros-jazzy-image-transport ros-jazzy-image-transport-plugins ros-jazzy-joy ros-jazzy-joy-teleop \
  ros-jazzy-rosbag2-storage-mcap ros-jazzy-rmw-fastrtps-cpp ros-jazzy-diagnostic-updater \
  python3-opencv python3-numpy python3-scipy python3-yaml
echo "== pip extras  $(date +%T)"
pip install --break-system-packages -q osqp==0.6.7.post3 onnxruntime
grep -q "ros/jazzy" /home/$U/.bashrc || echo "source /opt/ros/jazzy/setup.bash" >> /home/$U/.bashrc
echo "== ROS2_SETUP_DONE  $(date +%T)"
source /opt/ros/jazzy/setup.bash && ros2 pkg list | grep -cE "ackermann|robot_localization|vision_msgs"
