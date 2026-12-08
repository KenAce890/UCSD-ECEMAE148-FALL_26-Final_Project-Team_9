"""RadioMaster Pocket over Bluetooth (ExpressLRS "BLE Joystick" mode) -> sensor_msgs/Joy on rc/joy.

The radio's ELRS module shows up as a Bluetooth game controller named "ExpressLRS Joystick" (/dev/input/jsN).
This node finds it by name (so it never reads the F710), and republishes its state at a fixed rate while it is
connected: the radio only sends when a control moves. When the radio disconnects (out of range, turned off,
left the BLE Joystick screen) the device disappears and nothing is published, so the teleop stops sending and the
car stops, the same as letting go of RB/LB on the F710.

Joy layout (what config/ble.yaml expects), all in -1..1:
  axes[i] = the radio's joystick axis i (checked on the radio: 3 = right stick up/down, up +;
            4 = right stick left/right, left -; 1/0 = left stick; 2 = CH5 (SA); 5 = CH6; 6 = CH7 (SC, 3-pos))
  buttons[2*i] = axes[i] > 0.5,  buttons[2*i+1] = axes[i] < -0.5   (so a switch can be a deadman button)
Mode switch safety (arm_axes, default the mode switch, axis 6): after the radio (re)connects, that switch's buttons
stay off until it has been seen in the middle (off) position once, so the car never starts driving just because
the radio connected with the switch already on MANUAL or AUTO.

Check with: ./robocar26.sh ros2 topic echo /rc/joy
"""
import errno
import glob
import os
import struct

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import String

JS_EVENT_BUTTON, JS_EVENT_AXIS, JS_EVENT_INIT = 0x01, 0x02, 0x80


def find_js(name):
    for p in sorted(glob.glob("/sys/class/input/js*")):
        try:
            if open(os.path.join(p, "device", "name")).read().strip() == name:
                return "/dev/input/" + os.path.basename(p)
        except OSError:
            pass
    return None


class BleJoy(Node):
    def __init__(self):
        super().__init__("ble_joy")
        self.name = self.declare_parameter("device_name", "ExpressLRS Joystick").value
        self.n_axes = self.declare_parameter("num_axes", 9).value
        rate = self.declare_parameter("rate_hz", 30.0).value
        self.arm_axes = list(self.declare_parameter("arm_axes", [6]).value)
        self.armed = set()
        self.pub = self.create_publisher(Joy, "rc/joy", 10)
        self.status = self.create_publisher(String, "rc/status", 10)
        self.fd = None
        self.path = None
        self.axes = [0.0] * self.n_axes
        self.last_find = -1e9
        self.create_timer(1.0 / rate, self.tick)
        self.say(f"looking for '{self.name}'")

    def say(self, s):
        self.get_logger().info(s)
        self.status.publish(String(data=s))

    def close(self, why):
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None
            self.say(f"radio lost ({why}): publishing nothing")

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.fd is None:
            if now - self.last_find < 1.0:
                return
            self.last_find = now
            path = find_js(self.name)
            if path is None:
                return
            try:
                self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as e:
                self.get_logger().warn(f"open {path}: {e}")
                return
            self.path = path
            self.axes = [0.0] * self.n_axes
            self.armed = set()
            self.say(f"radio connected on {path}")
        try:
            while True:
                d = os.read(self.fd, 8)
                if len(d) < 8:
                    break
                _, v, typ, n = struct.unpack("IhBB", d)
                if typ & ~JS_EVENT_INIT == JS_EVENT_AXIS and n < self.n_axes:
                    self.axes[n] = max(-1.0, min(1.0, v / 32767.0))
        except BlockingIOError:
            pass
        except OSError as e:
            self.close(errno.errorcode.get(e.errno, str(e)))
            return
        for i in self.arm_axes:
            if i not in self.armed and i < self.n_axes and abs(self.axes[i]) < 0.5:
                self.armed.add(i)
                self.say(f"mode switch (axis {i}) seen in the middle: armed")
        if not os.path.exists(self.path):
            self.close("device removed")
            return
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.axes = list(self.axes)
        b = []
        for i, a in enumerate(self.axes):
            if i in self.arm_axes and i not in self.armed:
                b += [0, 0]
            else:
                b += [1 if a > 0.5 else 0, 1 if a < -0.5 else 0]
        msg.buttons = b
        self.pub.publish(msg)


def main():
    rclpy.init()
    n = BleJoy()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
