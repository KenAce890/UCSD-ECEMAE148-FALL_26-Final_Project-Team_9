"""Our driving stack against the Isaac Sim car (the PC), the same nodes and config files as car.launch.py:
ackermann_mux + drive_gate (car.yaml, require_speed_limit) + ekf_inputs + EKF (ekf.yaml) + obstacle_node
(perception.yaml) + costmap + planner (navigation.yaml) + nn_sim (the OAK's model, on the PC).
Not here: VESC / OAK drivers (Isaac Sim stands in), gamepad, lap recorder, SLAM (cuVSLAM is Jetson-only; the EKF
runs on wheels + gyro as with slam:=false).
    source ros2/pc/sim_env.sh; ros2 launch ros2/pc/isaac/sim_stack.launch.py [nav_params:=/path/to/navigation.yaml]
nav_params lets a sim experiment use a copy of navigation.yaml; the default is the car's own file.
nn:=false leaves nn_sim out (run_setting.sh starts it outside the Nano CPU/RAM cap: on the car the model runs on the camera)."""
import os
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from robocar26_localization.ekf_select import ekf_inputs_actions

def generate_launch_description():
    car = os.path.join(share("robocar26_bringup"), "config", "car.yaml")
    ekf = os.path.join(share("robocar26_localization"), "config", "ekf.yaml")
    per = os.path.join(share("robocar26_perception"), "config", "perception.yaml")
    nav_default = os.path.join(share("robocar26_navigation"), "config", "navigation.yaml")
    nav = LaunchConfiguration("nav_params")
    model = LaunchConfiguration("model")
    one = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return LaunchDescription([
        DeclareLaunchArgument("nav_params", default_value=nav_default),
        DeclareLaunchArgument("nn", default_value="true"),
        DeclareLaunchArgument("model", default_value=os.path.expanduser("~/models/robocar26_yolo11n_seg_256x416.onnx")),
        Node(package="ackermann_mux", executable="ackermann_mux", name="ackermann_mux", parameters=[car],
             remappings=[("ackermann_cmd", "ackermann_cmd_mux")], output="screen"),
        Node(package="robocar26_bringup", executable="drive_gate", name="drive_gate", parameters=[car, {"require_speed_limit": True}],
             output="screen"),
        *ekf_inputs_actions(ekf),        # ekf_inputs:=auto|cpp|py (auto: the C++ port if built)
        Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", parameters=[ekf], output="screen"),
        Node(package="robocar26_perception", executable="obstacle_node", name="obstacle_node", parameters=[per, {"view_port": 0}],
             output="screen", additional_env=one),
        Node(package="robocar26_navigation", executable="costmap_node", name="costmap_node", parameters=[nav, {"view_port": 0}],
             output="screen", additional_env=one),
        Node(package="robocar26_navigation", executable="planner_node", name="planner", parameters=[nav], output="screen",
             additional_env=one),
        ExecuteProcess(cmd=["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nn_sim.py"), "--model", model],
                       name="nn_sim", output="screen", condition=IfCondition(LaunchConfiguration("nn"))),
    ])
