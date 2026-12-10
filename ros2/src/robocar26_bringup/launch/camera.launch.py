"""OAK-D Pro W on the car: our camera node (color, aligned depth, IMU, obstacle model on the camera) +
the camera's place on the car from config/robot.yaml (TF base_link -> oak -> optical / IMU frames).

    ros2 launch robocar26_bringup camera.launch.py            USB 3: 640x400 color + aligned depth @ 30
    ros2 launch robocar26_bringup camera.launch.py usb:=2     USB 2: same @ 15, color as MJPEG
    ros2 launch robocar26_bringup camera.launch.py usb:=hires USB 3: 1280x800 (recording for splats)
    ... driver:=depthai                                        the class's depthai_ros_driver instead (no model)
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

DEPTHAI_PROFILES = {"3": "oak.yaml", "2": "oak_usb2.yaml", "hires": "oak_hires.yaml"}


def static_tf(name, parent, child, xyz, rpy):
    return Node(package="tf2_ros", executable="static_transform_publisher", name=name, output="log",
                arguments=["--x", str(xyz[0]), "--y", str(xyz[1]), "--z", str(xyz[2]),
                           "--roll", str(rpy[0]), "--pitch", str(rpy[1]), "--yaw", str(rpy[2]),
                           "--frame-id", parent, "--child-frame-id", child])


def camera(context):
    share = get_package_share_directory("robocar26_bringup")
    usb = LaunchConfiguration("usb").perform(context)
    driver = LaunchConfiguration("driver").perform(context)
    if usb not in DEPTHAI_PROFILES:
        raise RuntimeError(f"usb:={usb}? use one of {list(DEPTHAI_PROFILES)}")
    m = yaml.safe_load(open(os.path.join(share, "config", "robot.yaml")))["camera"]
    if driver == "depthai":
        args = {"name": "oak", "camera_model": "OAK-D-PRO-W", "parent_frame": "base_link",
                "params_file": os.path.join(share, "config", DEPTHAI_PROFILES[usb]),
                "cam_pos_x": str(m["x"]), "cam_pos_y": str(m["y"]), "cam_pos_z": str(m["z"]),
                "cam_roll": str(m["roll"]), "cam_pitch": str(m["pitch"]), "cam_yaw": str(m["yaw"])}
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("depthai_ros_driver"), "launch", "camera.launch.py")),
            launch_arguments=args.items())]
    perception = os.path.join(get_package_share_directory("robocar26_perception"), "config", "perception.yaml")
    return [
        Node(package="robocar26_perception", executable="oak_node", name="oak", output="screen",
             additional_env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
             parameters=[perception, {"usb2": usb == "2", "hires": usb == "hires"}]),
        # camera body on the car (robot.yaml); color lens at the center; optical frame = z forward, x right, y down
        static_tf("tf_oak", "base_link", "oak", (m["x"], m["y"], m["z"]), (m["roll"], m["pitch"], m["yaw"])),
        static_tf("tf_oak_rgb", "oak", "oak_rgb_camera_optical_frame", (0, 0, 0), (-1.5707963, 0, -1.5707963)),
        # oak_imu_frame: published by oak_node from the OAK's factory IMU calibration (child of the color optical frame)
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("usb", default_value="3", description="3, 2 or hires"),
        DeclareLaunchArgument("driver", default_value="robocar26", description="robocar26 (ours, with the model) or depthai"),
        OpaqueFunction(function=camera),
    ])
