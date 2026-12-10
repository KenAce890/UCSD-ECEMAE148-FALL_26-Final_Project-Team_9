"""Shared helpers: car geometry from robot.yaml / car.yaml, transforms."""
import math
import os

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory


def geometry():
    share = get_package_share_directory("robocar26_bringup")
    geo = yaml.safe_load(open(os.path.join(share, "config", "robot.yaml")))
    car = yaml.safe_load(open(os.path.join(share, "config", "car.yaml")))
    gate = car["drive_gate"]["ros__parameters"]
    return {"width": geo["car"]["width"], "length": geo["car"]["length"],
            "wheelbase": car["vesc_to_odom_node"]["ros__parameters"]["wheelbase"],
            "bumper_x": geo["car"]["rear_axle_to_front_bumper"],
            "max_steer": gate["max_steer"], "max_speed": gate["max_speed"], "max_reverse": gate["max_reverse"]}


def quat_to_mat(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def tf_to_rt(transform):
    """geometry_msgs/Transform -> (3x3 rotation, translation)."""
    t = transform.translation
    return quat_to_mat(transform.rotation), np.array([t.x, t.y, t.z])


def tf_to_xyyaw(transform):
    return transform.translation.x, transform.translation.y, yaw_of(transform.rotation)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def raw_stamp(data):
    """(sec, nanosec) of a serialized (CDR) message whose first field is a std_msgs/Header, without deserializing:
    lets a node receive big images as bytes and decode only the ones it uses."""
    import struct
    return struct.unpack_from("<iI" if data[1] == 1 else ">iI", data, 4)
