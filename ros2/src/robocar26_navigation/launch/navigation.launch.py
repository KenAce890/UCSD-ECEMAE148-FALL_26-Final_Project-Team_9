"""Feature 6 + 7: costmap (white lines as walls, obstacles, off-track) and planner (MPC, backing up).
Needs the camera, obstacle node and EKF running (car.launch.py starts everything).

    ros2 launch robocar26_navigation navigation.launch.py                  (planner off until /autonomy/enable)
    ros2 launch robocar26_navigation navigation.launch.py prior_map:=true  (start with the saved line map)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("robocar26_navigation"), "config", "navigation.yaml")
    one = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return LaunchDescription([
        DeclareLaunchArgument("prior_map", default_value="false"),
        DeclareLaunchArgument("enabled", default_value="false", description="planner drives right away (tests)"),
        Node(package="robocar26_navigation", executable="costmap_node", name="costmap_node", output="screen",
             parameters=[cfg, {"prior_map": ParameterValue(LaunchConfiguration("prior_map"), value_type=bool)}],
             additional_env=one),
        Node(package="robocar26_navigation", executable="planner_node", name="planner", output="screen",
             parameters=[cfg, {"enabled": ParameterValue(LaunchConfiguration("enabled"), value_type=bool)}],
             additional_env=one),
    ])
