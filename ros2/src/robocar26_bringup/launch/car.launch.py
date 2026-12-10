"""Everything built so far, in one command:
driving base (VESC, gamepad, safety gate, wheel odometry) + OAK camera with the obstacle model + EKF pose
+ obstacle node (speed limit; the gate then refuses forward driving if the obstacle check stops)
+ visual SLAM (RTAB-Map: map -> odom, loop closure)
+ costmap (white lines = walls) and planner (MPC; off until gamepad A or /autonomy/enable)
+ lap recorder (splat training data per lap) and, with pc:=true, the camera stream for the PC.

    ros2 launch robocar26_bringup car.launch.py                  (USB 3 camera, gamepad on, new map)
    ros2 launch robocar26_bringup car.launch.py usb:=2 joy:=false
    ros2 launch robocar26_bringup car.launch.py ble:=true   (RC radio over Bluetooth too)
    ros2 launch robocar26_bringup car.launch.py map:=localize    (drive on the saved map)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def include(pkg, name, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(pkg), "launch", name)),
        launch_arguments={k: v for k, v in args.items()}.items())


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("joy", default_value="true"),
        DeclareLaunchArgument("ble", default_value="false", description="also the RC radio over Bluetooth (config/ble.yaml)"),
        DeclareLaunchArgument("usb", default_value="3", description="camera profile: 3, 2 or hires"),
        include("robocar26_bringup", "base.launch.py", joy=LaunchConfiguration("joy"), ble=LaunchConfiguration("ble"),
                require_speed_limit="true"),
        include("robocar26_bringup", "camera.launch.py", usb=LaunchConfiguration("usb")),
        DeclareLaunchArgument("slam", default_value="true"),
        DeclareLaunchArgument("map", default_value="new", description="SLAM map: new, continue or localize"),
        DeclareLaunchArgument("vo", default_value="cuvslam", description="visual odometry: cuvslam (GPU, default) or rtabmap (CPU)"),
        DeclareLaunchArgument("rtabmap", default_value="false", description="RTAB-Map loop closure with cuVSLAM: off for laps (CPU)"),
        DeclareLaunchArgument("ekf_inputs", default_value="auto", description="EKF input node: auto (C++ if built), cpp or py"),
        include("robocar26_localization", "localization.launch.py", camera="false",
                slam=LaunchConfiguration("slam"), map=LaunchConfiguration("map"), vo=LaunchConfiguration("vo"),
                rtabmap=LaunchConfiguration("rtabmap"), ekf_inputs=LaunchConfiguration("ekf_inputs")),
        include("robocar26_perception", "perception.launch.py"),
        DeclareLaunchArgument("prior_map", default_value="false", description="start with the saved line map"),
        include("robocar26_navigation", "navigation.launch.py", prior_map=LaunchConfiguration("prior_map")),
        DeclareLaunchArgument("pc", default_value="false", description="stream color + depth to the PC (VIGS-Fusion)"),
        DeclareLaunchArgument("record_laps", default_value="true", description="keyframes for splats, lap by lap"),
        include("robocar26_mapping", "mapping.launch.py", pc=LaunchConfiguration("pc"), record_laps=LaunchConfiguration("record_laps")),
    ])
