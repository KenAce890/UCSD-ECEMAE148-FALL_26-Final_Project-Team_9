#!/usr/bin/env python3
"""Wait until a std_msgs/String topic delivers a message (default /sim/status). Exit 0 on a message, 1 on timeout.
Used instead of `ros2 topic echo --once`: the CLI adapts its QoS to the publisher's advertised QoS, and across
Isaac's bundled rmw_zenoh (0.2.9) and WSL's (0.2.13) it matched the topic but never received anything."""
import sys, time, rclpy
from std_msgs.msg import String
topic = sys.argv[1] if len(sys.argv) > 1 else "/sim/status"
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 240.0
rclpy.init(); n = rclpy.create_node("wait_topic")
got = []
n.create_subscription(String, topic, lambda m: got.append(m.data), 10)
t0 = time.time()
while not got and time.time() - t0 < timeout:
    rclpy.spin_once(n, timeout_sec=0.2)
print(got[0] if got else f"no {topic} after {timeout:.0f} s", flush=True)
sys.exit(0 if got else 1)
