# ROS round trip Windows <-> WSL without starting the sim: Isaac's bundled Jazzy rclpy.
# usage: dds_test.py fastdds <profile.xml> | dds_test.py zenoh
import os, sys, time
E = r"C:\isaacsim\exts\isaacsim.ros2.core"
os.environ["PATH"] = os.environ["PATH"] + ";" + E + r"\jazzy\lib;" + E + r"\bin"
os.add_dll_directory(E + r"\jazzy\lib")
sys.path.append(E + r"\jazzy\rclpy")   # appended: that folder carries its own numpy, which must not shadow Isaac's
os.environ.update(ROS_DISTRO="jazzy", ROS_DOMAIN_ID="42")
if sys.argv[1] == "zenoh":
    os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"
    os.environ["ZENOH_CONFIG_OVERRIDE"] = 'connect/endpoints=["tcp/127.0.0.1:7447"];listen/endpoints=["tcp/127.0.0.1:0"];scouting/multicast/enabled=false'
else:
    os.environ["RMW_IMPLEMENTATION"] = "rmw_fastrtps_cpp"
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = sys.argv[2]
import rclpy
from std_msgs.msg import String
rclpy.init(); n = rclpy.create_node("dds_test_win")
got = []
n.create_subscription(String, "/dds_pong", lambda m: got.append(m.data), 10)
pub = n.create_publisher(String, "/dds_ping", 10)
t0 = time.time()
while time.time() - t0 < 20:
    pub.publish(String(data="ping from windows")); rclpy.spin_once(n, timeout_sec=0.2)
print("WIN received", len(got), got[:1], "nodes:", n.get_node_names(), flush=True)
