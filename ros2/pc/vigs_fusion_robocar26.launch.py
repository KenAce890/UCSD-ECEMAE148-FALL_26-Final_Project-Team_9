"""VIGS-Fusion on the PC with the robocar26 camera stream (car: ./robocar26.sh car pc:=true).
Copy into VIGS-Fusion's launch/ folder (or run it with `ros2 launch ./vigs_fusion_robocar26.launch.py`).
Differences from VIGS-Fusion's own launch: no bag (live, use_sim_time False), no cuda_depth_register (the OAK's depth
is already aligned to color), no static IMU->camera transform (the car publishes it on /tf_static: oak_imu_frame ->
oak_rgb_camera_optical_frame). UNTESTED with VIGS-Fusion itself (its repo is experimental); see README.md.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="vigs_fusion", executable="gaussian_splatting_slam_node", name="vigs_fusion", output="screen",
             remappings=[("image_color", "/pc/rgb"), ("image_depth", "/pc/depth"), ("camera_info", "/pc/rgb/camera_info"),
                         ("imu_preint", "/oak/imu/data"), ("imu", "/oak/imu/data"), ("odom", "/odom_gs")],
             parameters=[{
                 "use_sim_time": False,
                 "color_transport": "compressed",        # /pc/rgb/compressed (JPEG)
                 "depth_transport": "compressedDepth",   # /pc/depth/compressedDepth (PNG, 16UC1 mm)
                 "world_frame_id": "vigs_map",           # its own frame: not the car's SLAM map
                 "downsample": True,
                 "viewer": True,
                 # OAK-D Pro W IMU (BMI270) noise, rough datasheet-level values; tune if it diverges
                 "acc_n": 0.1, "gyr_n": 0.005, "acc_w": 0.002, "gyr_w": 4.0e-5,
                 # the rest as in VIGS-Fusion's own launch file
                 "pose_iterations": 12, "update_iterations": 8, "eta_pose": 1.e-5, "eta_update": 0.5e-3,
                 "gauss_init_size_px": 3, "nb_pyr_levels": 3, "covisibility_threshold": 0.85, "optimizer": "adam",
                 "w_depth": 1.0, "w_dist": 0.1, "pose_estimation_method": "WarpingMultipleRendering",
             }]),
    ])
