import os, sys
if len(sys.argv) > 1: os.environ["ROS_DISTRO"] = sys.argv[1]
os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
os.environ["ROS_DOMAIN_ID"] = "42"
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils import extensions
extensions.enable_extension("isaacsim.ros2.bridge")
app.update()
import rclpy
from rclpy.utilities import get_rmw_implementation_identifier
rclpy.init()
print("RESULT distro", os.environ.get("ROS_DISTRO"), "env RMW", os.environ.get("RMW_IMPLEMENTATION"),
      "rmw in use", get_rmw_implementation_identifier(), "rclpy", rclpy.__file__)
rclpy.shutdown()
app.close()
