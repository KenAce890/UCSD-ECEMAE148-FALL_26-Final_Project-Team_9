"""VIGS-Fusion on the car (its own container, robocar26-vigs; started by ./robocar26.sh vigs).
Needs the car's stack running (camera + IMU + TF): ./robocar26.sh car ...
Memory: GPU buffers are reserved at start for max_gaussians (patch_vigs.py); the container is capped at 2.2 GB.
Splats (on the T7, /data = /mnt/t7/robocar): /data/splats/vigs/<date_time>/latest.ply (every save_every_s and at stop)
and lap_N.ply at each lap (lap recorder); run_vigs.sh packs them to .splat.gz when VIGS stops.
Status: /vigs/status (JSON). Its pose (/vigs/odom, frame vigs_map) is not used for driving.
"""
import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("max_gaussians", default_value="1500000"),
        DeclareLaunchArgument("tile_reserve", default_value="8", description="tile entries reserved per Gaussian (sims peaked at 1.2; 12 B each)"),
        DeclareLaunchArgument("max_keyframes", default_value="600", description="2026-12-09: 150 filled in ~30 s of driving, then prune ran every frame and the map shrank 85%; ~2.4 MB each"),
        DeclareLaunchArgument("update_iterations", default_value="8", description="mapping optimization steps per keyframe (lighter: 4)"),
        DeclareLaunchArgument("covisibility", default_value="0.6", description="new keyframe when less of the last one is in view; 0.85 made ~5/s while driving (2026-12-09)"),
        DeclareLaunchArgument("save_dir", default_value="/data/splats/vigs/" + time.strftime("%Y%m%d_%H%M%S"),
                              description="on the T7; a new folder each run so splats never overwrite each other"),
        DeclareLaunchArgument("save_every_s", default_value="30.0",
                              description="latest.ply this often (~0.2 s for 125k Gaussians); a VIGS crash loses at most this much"),
        DeclareLaunchArgument("prefix", default_value="", description="debug wrapper, e.g. cuda-gdb ... --args"),
        DeclareLaunchArgument("roi", default_value="true", description="trim to the track area (patch_vigs.py 8)"),
        DeclareLaunchArgument("roi_radius", default_value="3.0", description="m sideways from where the car drove"),
        # IMU noise VIGS assumes (continuous-time densities). Too small -> VIGS trusts the IMU over the camera and its
        # velocity runs away (dataset 1 replay 2026-12-07: off by km within 8 s of driving at 0.005 gyro / 0.1 accel)
        DeclareLaunchArgument("acc_n", default_value="0.1"), DeclareLaunchArgument("gyr_n", default_value="0.005"),
        DeclareLaunchArgument("acc_w", default_value="0.002"), DeclareLaunchArgument("gyr_w", default_value="4.0e-5"),
        DeclareLaunchArgument("pose_method", default_value="WarpingMultipleRendering",
                              description="Full | WarpingSingleRendering | WarpingMultipleRendering"),
        # Where the camera pose comes from (patch_vigs.py 14). VIGS's own tracking drifted even with the car parked.
        DeclareLaunchArgument("pose_source", default_value="ekf",
                              description="ekf (the car's EKF via TF) | ekf_refine (EKF leads, VIGS confirms/corrects) | vigs"),
        DeclareLaunchArgument("pose_frame", default_value="odom",
                              description="TF frame VIGS takes the camera pose in: odom (EKF, live) | map (loop-closed, tools/postdrive)"),
        DeclareLaunchArgument("refine_per_m", default_value="0.02",
                              description="ekf_refine: m of correction per m driven since the last alignment"),
        DeclareLaunchArgument("refine_deg_per_m", default_value="0.5", description="ekf_refine: degrees per m driven"),
        DeclareLaunchArgument("refine_keyframes_only", default_value="true",
                              description="ekf_refine: align only at new keyframes (skips VIGS's per-frame alignment)"),
        Node(package="vigs_fusion", executable="gaussian_splatting_slam_node", name="vigs", output="screen",
             prefix=arg("prefix"),
             remappings=[("image_color", "/oak/rgb/image_raw"), ("image_depth", "/oak/stereo/image_raw"),
                         ("camera_info", "/oak/rgb/camera_info"), ("imu_preint", "/oak/imu/data"), ("imu", "/oak/imu/data"),
                         ("odom", "/vigs/odom"), ("odom_imu", "/vigs/odom_imu"),
                         ("class_mask", "/oak/nn/classes")],
             parameters=[{
                 "max_gaussians": arg("max_gaussians"), "tile_reserve": arg("tile_reserve"),
                 "max_keyframes": arg("max_keyframes"), "save_dir": arg("save_dir"), "save_every_s": arg("save_every_s"),
                 "roi_enabled": arg("roi"), "roi_radius": arg("roi_radius"), "roi_lookahead": 6.0,
                 "roi_z_min": -0.6, "roi_z_max": 2.3, "roi_max_scale": 0.3,
                 "person_dilate_px": 9, "obstacle_edge_px": 3,
                 "color_transport": "raw", "depth_transport": "raw",
                 "world_frame_id": "vigs_map", "downsample": True, "viewer": False, "use_sim_time": False,
                 # OAK-D Pro W IMU (BMI270), datasheet-level noise
                 "acc_n": arg("acc_n"), "gyr_n": arg("gyr_n"), "acc_w": arg("acc_w"), "gyr_w": arg("gyr_w"),
                 # as in VIGS-Fusion's own launch
                 "pose_iterations": 12, "update_iterations": ParameterValue(arg("update_iterations"), value_type=int), "eta_pose": 1.e-5, "eta_update": 0.5e-3,
                 "gauss_init_size_px": 3, "nb_pyr_levels": 3, "covisibility_threshold": ParameterValue(arg("covisibility"), value_type=float), "optimizer": "adam",
                 "w_depth": 1.0, "w_dist": 0.1, "pose_estimation_method": arg("pose_method"),
                 "pose_source": arg("pose_source"), "odom_frame": arg("pose_frame"),
                 "refine_per_m": arg("refine_per_m"), "refine_deg_per_m": arg("refine_deg_per_m"),
                 "refine_keyframes_only": arg("refine_keyframes_only"),
             }]),
    ])
