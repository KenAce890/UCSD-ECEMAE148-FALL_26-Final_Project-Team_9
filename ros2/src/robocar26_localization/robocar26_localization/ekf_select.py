"""Which ekf_inputs to start, for the launch files: launch argument ekf_inputs:=auto|cpp|py.

auto (default): the C++ port (package robocar26_ekf_inputs) if it is built, else the Python node. Same node name,
topics, parameters and math; the C++ one uses ~1/3 of the CPU (2026-12-09, real dataset1 replay on the PC: 0.037 vs
0.114 PC cores, ~2.3 % vs ~7 % of the Nano). If the C++ package didn't build, auto falls back to Python and says so.
"""
from ament_index_python.packages import PackageNotFoundError, get_package_prefix
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CPP_PKG = "robocar26_ekf_inputs"
PY_PKG = "robocar26_localization"
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def _pick(context, ekf_yaml):
    choice = LaunchConfiguration("ekf_inputs").perform(context).strip().lower()
    if choice not in ("auto", "cpp", "py"):
        raise RuntimeError(f"ekf_inputs:={choice}: use auto, cpp or py")
    pkg, note = PY_PKG, "Python (ekf_inputs:=py)"
    if choice in ("auto", "cpp"):
        try:
            get_package_prefix(CPP_PKG)
            pkg, note = CPP_PKG, "C++"
        except PackageNotFoundError:
            if choice == "cpp":
                raise RuntimeError(f"ekf_inputs:=cpp but {CPP_PKG} is not built (colcon build)")
            note = f"Python ({CPP_PKG} not built)"
    return [LogInfo(msg=f"ekf_inputs: {note}"),
            Node(package=pkg, executable="ekf_inputs", name="ekf_inputs", parameters=[ekf_yaml], output="screen",
                 additional_env=ONE_THREAD)]


def ekf_inputs_actions(ekf_yaml):
    """The launch argument and the node, to put in a LaunchDescription."""
    return [DeclareLaunchArgument("ekf_inputs", default_value="auto", description="auto (C++ if built), cpp or py"),
            OpaqueFunction(function=_pick, args=[ekf_yaml])]
