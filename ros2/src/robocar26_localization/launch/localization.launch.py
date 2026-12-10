"""Pose: OAK camera (for its IMU) + ekf_inputs + EKF.  Run together with the base (VESC odometry).

    ros2 launch robocar26_localization localization.launch.py              (starts the camera too)
    ros2 launch robocar26_localization localization.launch.py camera:=false (camera already running)
    ... ekf_inputs:=auto|cpp|py (auto = C++ if built)
    ... slam:=false (EKF only)   map:=new|continue|localize (see slam.launch.py)
Output: /odometry/filtered and TF odom -> base_link; with SLAM also TF map -> odom.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from robocar26_localization.ekf_select import ekf_inputs_actions


def generate_launch_description():
    ekf = os.path.join(get_package_share_directory("robocar26_localization"), "config", "ekf.yaml")
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("robocar26_bringup"), "launch", "camera.launch.py")),
        launch_arguments={"usb": LaunchConfiguration("usb")}.items(),
        condition=IfCondition(LaunchConfiguration("camera")))
    return LaunchDescription([
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("usb", default_value="3", description="camera profile: 3, 2 or hires"),
        DeclareLaunchArgument("slam", default_value="true"),
        DeclareLaunchArgument("map", default_value="new", description="SLAM map: new, continue or localize"),
        DeclareLaunchArgument("vo", default_value="cuvslam", description="visual odometry: cuvslam (GPU, default) or rtabmap (CPU)"),
        DeclareLaunchArgument("rtabmap", default_value="false", description="RTAB-Map loop closure with cuVSLAM: off for laps (CPU)"),
        camera,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("robocar26_localization"), "launch", "slam.launch.py")),
            launch_arguments={"map": LaunchConfiguration("map"), "vo": LaunchConfiguration("vo"), "rtabmap": LaunchConfiguration("rtabmap")}.items(), condition=IfCondition(LaunchConfiguration("slam"))),
        *ekf_inputs_actions(ekf),        # ekf_inputs:=auto|cpp|py (auto: the C++ port if built)
        # nice -10: at load spikes (stack start, VIGS/RTAB-Map keyframes) the 30 Hz filter missed its period by 1-2
        # cycles (up to 0.29 s at start-up in dataset 2); a higher priority keeps it on time. The car container is
        # root + privileged, so raising priority is allowed; elsewhere nice just fails over to normal priority.
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", parameters=[ekf], output="screen",
             prefix="nice -n -10"),
    ])
