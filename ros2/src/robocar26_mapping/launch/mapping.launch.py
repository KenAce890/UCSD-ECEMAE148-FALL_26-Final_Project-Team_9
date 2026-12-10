"""Feature 8: lap recorder (splat training sets, lap by lap) and, with pc:=true, the camera stream for the PC.

    ros2 launch robocar26_mapping mapping.launch.py            (lap recorder only)
    ros2 launch robocar26_mapping mapping.launch.py pc:=true   (+ compressed color/depth for VIGS-Fusion on the PC)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("robocar26_mapping"), "config", "mapping.yaml")
    one = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return LaunchDescription([
        DeclareLaunchArgument("pc", default_value="false", description="stream the camera to the PC"),
        DeclareLaunchArgument("record_laps", default_value="true"),
        Node(package="robocar26_mapping", executable="lap_recorder", name="lap_recorder", parameters=[cfg],
             additional_env=one, output="screen", condition=IfCondition(LaunchConfiguration("record_laps"))),
        Node(package="robocar26_mapping", executable="pc_stream", name="pc_stream", parameters=[cfg],
             additional_env=one, output="screen", condition=IfCondition(LaunchConfiguration("pc"))),
    ])
