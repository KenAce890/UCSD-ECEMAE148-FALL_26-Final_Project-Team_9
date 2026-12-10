"""Feature 5: visual SLAM (RTAB-Map) on the OAK's color + aligned depth. Needs the camera + EKF running.

    ros2 launch robocar26_localization slam.launch.py                 (new map: the old database is moved aside)
    ros2 launch robocar26_localization slam.launch.py map:=continue   (keep adding to /data/maps/rtabmap.db)
    ros2 launch robocar26_localization slam.launch.py map:=localize   (use the saved map as it is: prior map)
    vo:=cuvslam  visual odometry by NVIDIA cuVSLAM on the GPU (RGB-D mode) instead of RTAB-Map's on the CPU
Output: TF map -> odom, /slam/odom (visual odometry), /slam/map (grid), /slam/info, /slam/mapGraph.
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def nodes(context):
    cfg = os.path.join(get_package_share_directory("robocar26_localization"), "config", "slam.yaml")
    mode = context.launch_configurations["map"]
    db = context.launch_configurations["database"]
    extra, acts = {}, []
    if mode == "new":
        # keep the previous map: rename it (before rtabmap starts) instead of deleting
        os.makedirs(os.path.dirname(db), exist_ok=True)
        if os.path.exists(db):
            os.rename(db, db[:-3] + time.strftime("_%Y%m%d_%H%M%S") + ".db")
    elif mode == "localize":
        extra = {"Mem/IncrementalMemory": "false", "Mem/InitWMWithAllNodes": "true"}
    cam = [("rgb/image", "/oak/rgb/image_raw"), ("depth/image", "/oak/stereo/image_raw"), ("rgb/camera_info", "/oak/rgb/camera_info")]
    # RTAB-Map needs a newer diagnostic_updater than the rest of the image (see docker/Dockerfile)
    one = {"OMP_NUM_THREADS": "1", "LD_LIBRARY_PATH": "/opt/rtabmap_libs:" + os.environ.get("LD_LIBRARY_PATH", "")}
    if context.launch_configurations["vo"] == "cuvslam":
        # cuVSLAM on the GPU, visual odometry only: no TF (the EKF owns odom -> base_link, RTAB-Map map -> odom)
        acts.append(ComposableNodeContainer(
            name="cuvslam_container", namespace="slam", package="rclcpp_components", executable="component_container_mt",
            output="screen", arguments=["--ros-args", "--log-level", "warn"],
            composable_node_descriptions=[ComposableNode(
                package="isaac_ros_visual_slam", plugin="nvidia::isaac_ros::visual_slam::VisualSlamNode",
                name="visual_slam", namespace="slam",
                parameters=[{
                    "tracking_mode": 2,                    # RGB-D: one camera + its aligned depth
                    "num_cameras": 1, "depth_camera_id": 0, "depth_scale_factor": 1000.0,   # depth in mm
                    "rectified_images": False,             # OAK color isn't undistorted; it uses camera_info's model
                    "base_frame": "base_link", "odom_frame": "vo", "map_frame": "vo_map",
                    "publish_odom_to_base_tf": False, "publish_map_to_odom_tf": False,
                    "enable_localization_n_mapping": False,   # odometry only (RTAB-Map does the map + loop closure)
                    "enable_ground_constraint_in_odometry": True,   # car on a flat floor
                    "image_jitter_threshold_ms": 120.0,    # 15 fps on USB 2 (67 ms between frames)
                    "sync_matching_threshold_ms": 5.0,     # depth carries its color frame's exact stamp
                    "enable_slam_visualization": False, "enable_observations_view": False,
                    "enable_landmarks_view": False,
                }],
                remappings=[("visual_slam/image_0", "/oak/rgb/image_mono"), ("visual_slam/camera_info_0", "/oak/rgb/camera_info"),
                            ("visual_slam/depth_0", "/oak/stereo/image_raw"),
                            ("visual_slam/tracking/odometry", "/slam/odom")])]))
    else:
        acts.append(Node(package="rtabmap_odom", executable="rgbd_odometry", name="rgbd_odometry", namespace="slam",
                         parameters=[cfg], additional_env=one, output="screen", arguments=["--ros-args", "--log-level", "warn"]))
    # rtabmap:=false (default): with cuVSLAM, RTAB-Map only adds map -> odom (loop closure) for the saved line map
    # and lap_recorder poses; nothing that drives uses it (EKF: cuVSLAM VO; VIGS: EKF), and its ~2/3 core starved
    # the costmap to 3 Hz on the real car (2026-12-09: jerky stop-start and zigzag; smooth with it off)
    if context.launch_configurations["vo"] == "cuvslam" and context.launch_configurations.get("rtabmap", "false") != "true":
        return acts
    return acts + [
        Node(package="rtabmap_sync", executable="rgbd_sync", name="rgbd_sync", namespace="slam", parameters=[cfg],
             remappings=cam, additional_env=one, output="screen"),
        Node(package="rtabmap_slam", executable="rtabmap", name="rtabmap", namespace="slam",
             parameters=[cfg, {"database_path": db}, extra], additional_env=one, output="screen",
             arguments=["--ros-args", "--log-level", "warn"]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value="new", description="new, continue or localize"),
        DeclareLaunchArgument("rtabmap", default_value="false", description="RTAB-Map loop closure with cuVSLAM (map -> odom): off for laps"),
        DeclareLaunchArgument("database", default_value="/data/maps/rtabmap.db"),
        DeclareLaunchArgument("vo", default_value="cuvslam", description="visual odometry: cuvslam (GPU, default) or rtabmap (CPU)"),
        OpaqueFunction(function=nodes),
    ])
