"""
Measure speed_to_erpm_gain (how many motor electrical RPM = 1 m/s) by driving a measured distance.

  1. Start the base (./robocar26.sh base) with the drive battery on.
  2. In a second terminal: ./robocar26.sh ros2 run robocar26_bringup calibrate_speed --ros-args -p distance:=2.0
  3. Mark a start and an end line `distance` meters apart. Car at the start line, press Enter, drive it
     slowly and straight with the gamepad to the end line, stop, press Enter.
     (The motor is sensorless: the VESC only counts wheel turns while it is driving the motor, so pushing
     the car by hand doesn't work.)

The VESC counts 6 tachometer steps per electrical revolution, so
    erpm per (m/s) = 60 * steps / (6 * distance) = 10 * steps / distance
Put the result into config/car.yaml (ackermann_to_vesc_node AND vesc_to_odom_node), rebuild, and check
it by driving: the wheel odometry (/odom) should then read the same distance you rolled.
"""
import threading

import rclpy
from rclpy.node import Node
from vesc_msgs.msg import VescStateStamped


class CalibrateSpeed(Node):
    def __init__(self):
        super().__init__("calibrate_speed")
        self.distance = self.declare_parameter("distance", 2.0).value
        self.tach = None
        self.create_subscription(VescStateStamped, "sensors/core", self.on_state, 10)

    def on_state(self, msg):
        self.tach = msg.state.displacement


def main():
    rclpy.init()
    node = CalibrateSpeed()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print("waiting for the VESC (sensors/core)... is the base running?")
    while rclpy.ok() and node.tach is None:
        threading.Event().wait(0.1)
    input(f"car at the start line? press Enter, then drive it slowly and straight {node.distance} m with the gamepad")
    start = node.tach
    input(f"stopped exactly at {node.distance} m? press Enter")
    steps = node.tach - start
    if abs(steps) < 20:
        print(f"only {steps} tachometer steps: the VESC didn't see the motor turn (drive battery on? did it drive?)")
    else:
        gain = 10.0 * abs(steps) / node.distance
        print(f"\n{steps} steps over {node.distance} m")
        print(f"speed_to_erpm_gain: {gain:.1f}" + ("   (steps were negative: set throttle direction, see README)" if steps < 0 else ""))
        print("put it in config/car.yaml for ackermann_to_vesc_node and vesc_to_odom_node, then ./robocar26.sh build")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
