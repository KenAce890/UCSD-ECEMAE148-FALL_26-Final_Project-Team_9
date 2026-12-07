# robocar26 image = the class image (ROS 2 Jazzy, VESC, EKF, SLAM packages) + what our nodes add.
#   built by ./robocar26.sh the first time (or: docker build -t robocar26:latest ros2/docker)
FROM ghcr.io/ucsd-silberman-classes-and-projects/ucsd_robocar:stable

# depthai 2.34 for our OAK node (the obstacle model .blob and its code use the depthai 2 API).
# Kept in /opt/depthai2 so the image's own depthai 3 stays untouched; oak_node puts it first on its path.
RUN pip install --break-system-packages --no-cache-dir --no-deps --target /opt/depthai2 depthai==2.34.0.0

# Feature 5: RTAB-Map visual SLAM (RGB-D + loop closure, runs on the CPU) and image compression for streaming to the PC.
# Feature 7: OSQP, the QP solver of the MPC.
# RTAB-Map's current build needs diagnostic_updater 4.2.7, which dropped a constructor the class image's
# ackermann_mux and robot_localization were built with. So: the new library goes to /opt/rtabmap_libs (only the
# RTAB-Map nodes load it, see slam.launch.py) and the old one stays in /opt/ros/jazzy/lib for everything else.
RUN cp /opt/ros/jazzy/lib/libdiagnostic_updater.so /tmp/libdiagnostic_updater.so.old \
 && apt-get update && apt-get install -y --no-install-recommends ros-jazzy-rtabmap-ros ros-jazzy-image-transport-plugins ros-jazzy-diagnostic-updater \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /opt/rtabmap_libs && mv /opt/ros/jazzy/lib/libdiagnostic_updater.so /opt/rtabmap_libs/ \
 && mv /tmp/libdiagnostic_updater.so.old /opt/ros/jazzy/lib/libdiagnostic_updater.so \
 && pip install --break-system-packages --no-cache-dir osqp==0.6.7.post3

# cuVSLAM on the GPU (NVIDIA Isaac ROS 4.6: the release for ROS 2 Jazzy that supports Jetson Orin + JetPack 7.2).
# Replaces RTAB-Map's CPU visual odometry. Needs CUDA 13.2 + VPI from the Jetson's own NVIDIA repo (r39.2, same as
# the host); the container runs with --runtime nvidia (robocar26.sh). Checked: installs new packages only, upgrades
# nothing already in the image (so the mux / EKF keep their libraries).
COPY jetson-ota-public.asc /etc/apt/trusted.gpg.d/jetson-ota-public.asc
RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg \
 && curl -fsSL https://isaac.download.nvidia.com/isaac-ros/repos.key | gpg --dearmor -o /usr/share/keyrings/nvidia-isaac-ros.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/nvidia-isaac-ros.gpg] https://isaac.download.nvidia.com/isaac-ros/release-4.6 noble-jetpack main" \
      > /etc/apt/sources.list.d/nvidia-isaac-ros.list \
 && echo "deb https://repo.download.nvidia.com/jetson/common r39.2 main" > /etc/apt/sources.list.d/nvidia-l4t.list \
 && apt-get update && apt-get install -y --no-install-recommends ros-jazzy-isaac-ros-visual-slam \
 && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all
