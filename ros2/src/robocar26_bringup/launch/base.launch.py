"""robocar26 driving base: VESC + wheel odometry + gamepad + ackermann_mux + safety gate.

    ros2 launch robocar26_bringup base.launch.py            (gamepad on)
    ros2 launch robocar26_bringup base.launch.py joy:=false (no gamepad, e.g. autopilot tests)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("robocar26_bringup")
    car = os.path.join(share, "config", "car.yaml")
    joy = os.path.join(share, "config", "joy.yaml")
    use_joy = LaunchConfiguration("joy")
    return LaunchDescription([
        DeclareLaunchArgument("joy", default_value="true", description="start the gamepad nodes"),
        DeclareLaunchArgument("require_speed_limit", default_value="false",
                              description="true when the obstacle node runs: no forward driving without it"),
        Node(package="vesc_driver", executable="vesc_driver_node", name="vesc_driver_node",
             parameters=[car], output="screen"),
        Node(package="vesc_ackermann", executable="ackermann_to_vesc_node", name="ackermann_to_vesc_node",
             parameters=[car], output="screen"),
        Node(package="vesc_ackermann", executable="vesc_to_odom_node", name="vesc_to_odom_node",
             parameters=[car], output="screen"),
        Node(package="ackermann_mux", executable="ackermann_mux", name="ackermann_mux",
             parameters=[car], remappings=[("ackermann_cmd", "ackermann_cmd_mux")], output="screen"),
        Node(package="robocar26_bringup", executable="drive_gate", name="drive_gate",
             parameters=[car, {"require_speed_limit": ParameterValue(LaunchConfiguration("require_speed_limit"), value_type=bool)}],
             output="screen"),
        Node(package="joy", executable="joy_node", name="joy", parameters=[joy], condition=IfCondition(use_joy)),
        Node(package="joy_teleop", executable="joy_teleop", name="joy_teleop", parameters=[joy],
             condition=IfCondition(use_joy), output="screen"),
    ])
