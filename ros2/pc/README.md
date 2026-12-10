# The PC side (feature 8): splats lap by lap, VIGS-Fusion live

The car never trains anything; it records and streams. The PC (RTX 5070-class GPU) does the heavy work.

## 1. Splats, lap by lap (works without ROS on the PC)

On the car, `./robocar26.sh car` runs the **lap recorder**: sharp keyframes every 15 cm with their SLAM pose.
Each time the car passes the lap start, it writes `/mnt/t7/robocar/splats/<run>/lap_N/` (nerfstudio format:
`transforms.json` with undistorted pinhole images, depth in mm, and `sparse_pc.ply` start points).

Get it to the PC, either by hand:

    rsync -a jetson@<car>:/mnt/t7/robocar/splats/<run> /data/robocar26/

or automatically after every lap: set `pc_dest: "me@my-pc:/data/robocar26"` in
`ros2/src/robocar26_mapping/config/mapping.yaml` (the car needs an ssh key for the PC).

Train (needs `pip install nerfstudio`):

    ./train_laps.sh /data/robocar26/<run>        # trains lap_1, lap_2, ... as they arrive -> lap_N/splat.ply

Poses are in the car's SLAM `map` frame (meters, z up), so splats of different laps line up with each other and
with the car's map. Note: frames recorded before a loop closure keep the pose they had then.

## 2. VIGS-Fusion live (needs ROS 2 on the PC, same network as the car)

Car: `./robocar26.sh car pc:=true` adds `pc_stream`: `/pc/rgb/compressed` (JPEG), `/pc/depth/compressedDepth`
(lossless PNG, mm), `/pc/rgb/camera_info`, 10 frames/s (~1-2 MB/s), plus `/oak/imu/data` and `/tf_static` as is.

PC: same `ROS_DOMAIN_ID=26`, and the Fast DDS profile `ros2/fastdds.xml` (`export
FASTRTPS_DEFAULT_PROFILES_FILE=.../fastdds.xml`). Check: `ros2 topic hz /pc/rgb/compressed`.
Build VIGS-Fusion as its README says (ROS 2 Rolling, CUDA >= 12, OpenCV with CUDA + contrib, Ceres 2.0,
SuiteSparse 5.10.1). Its own launch also wants a `cuda_depth_register` package that is not in its repo; our
launch doesn't need it (the OAK's depth is already aligned to color):

    ros2 launch ./vigs_fusion_robocar26.launch.py

ROS versions: the car is Jazzy, VIGS-Fusion is Rolling. Plain messages (images, IMU, TF) usually work between
them; if not, run VIGS-Fusion in a Jazzy build or record a bag on the car (`./robocar26.sh record`) and play it.
Its odometry comes out on `/odom_gs` (frame `vigs_map`). It is not fed back to the car: the car's EKF + RTAB-Map
stay in charge of driving; compare `/odom_gs` with `/odometry/filtered` first.

**Not tested**: VIGS-Fusion itself (no ROS/GPU PC was reachable from here). Tested on the car: the stream topics,
their rates and bandwidth, and the lap recorder (tests/mapping_sim_check.py).
