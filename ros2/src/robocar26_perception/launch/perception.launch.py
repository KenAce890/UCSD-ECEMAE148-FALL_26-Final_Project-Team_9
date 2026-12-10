"""Obstacle node (the camera node is started by robocar26_bringup camera.launch.py / car.launch.py)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("robocar26_perception"), "config", "perception.yaml")
    return LaunchDescription([
        Node(package="robocar26_perception", executable="obstacle_node", name="obstacle_node", parameters=[cfg], output="screen",
             additional_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
    ])
