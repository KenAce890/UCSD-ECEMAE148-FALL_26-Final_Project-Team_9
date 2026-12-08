"""RC radio (RadioMaster Pocket, ExpressLRS) as a second controller, next to the F710 gamepad (which stays as is).

An ELRS receiver on a USB-serial adapter talks CRSF (420000 baud): 16 channels, 11 bits each. This node publishes
them as a sensor_msgs/Joy on rc/joy, which a second joy_teleop (config/rc.yaml) turns into the same commands the
gamepad gives (drive_teleop, autonomy/enable, estop):
  axes[i]    = channel i+1, -1..1 (172 -> -1, 992 -> 0, 1811 -> +1); the sticks, + = up / right
  buttons    = per channel 5..16 (the switches) two buttons: 2*(c-5) = switch high (> +0.5),
               2*(c-5)+1 = switch low (< -0.5); a 3-position switch in the middle presses neither
Link lost (no channel frames for timeout_s, or the receiver reports link quality 0 = failsafe): nothing is
published, so every hold-to-drive command stops, exactly like letting go of the gamepad.
Wiring: receiver TX -> adapter RX, receiver RX -> adapter TX, 5 V, GND. Port: use /dev/serial/by-id/... so the
VESC (also a USB serial device) is never opened by mistake.
"""
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import String

CRSF_SYNC = (0xC8, 0xEA, 0xEE)
RC_CHANNELS = 0x16
LINK_STATS = 0x14


def crc8_dvb_s2(data):
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0xD5) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def unpack_channels(p):
    """22 bytes -> 16 channels of 11 bits, little-endian bit order."""
    v = int.from_bytes(bytes(p[:22]), "little")
    return [(v >> (11 * i)) & 0x7FF for i in range(16)]


class CrsfParser:
    """Feed bytes, get (type, payload) frames with a valid CRC."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data):
        self.buf += data
        out = []
        while len(self.buf) >= 4:
            if self.buf[0] not in CRSF_SYNC:
                del self.buf[0]
                continue
            n = self.buf[1]
            if n < 2 or n > 62:
                del self.buf[0]
                continue
            if len(self.buf) < n + 2:
                break
            frame = bytes(self.buf[2:n + 2])            # type + payload + crc
            if crc8_dvb_s2(frame[:-1]) == frame[-1]:
                out.append((frame[0], frame[1:-1]))
                del self.buf[:n + 2]
            else:
                del self.buf[0]
        return out


def norm(c):
    return max(-1.0, min(1.0, (c - 992) / 819.5))


class CrsfJoy(Node):
    def __init__(self):
        super().__init__("crsf_joy")
        self.port = self.declare_parameter("port", "").value
        self.baud = int(self.declare_parameter("baud", 420000).value)
        self.timeout = self.declare_parameter("timeout_s", 0.25).value
        self.rate = self.declare_parameter("max_rate_hz", 50.0).value
        self.pub = self.create_publisher(Joy, "rc/joy", 10)
        self.status = self.create_publisher(String, "rc/status", 10)
        self.parser = CrsfParser()
        self.ser = None
        self.last_rc = 0.0
        self.last_pub = 0.0
        self.lq = None
        self.state = ""
        self.create_timer(0.005, self.poll)
        self.create_timer(1.0, self.report)

    def open(self):
        import serial
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0)
            self.get_logger().info(f"RC receiver on {self.port} ({self.baud} baud)")
        except Exception as e:  # noqa: BLE001
            self.ser = None
            self.set_state(f"no receiver at {self.port!r}: {e}")

    def set_state(self, s):
        if s != self.state:
            self.state = s
            self.get_logger().info(s)
            self.status.publish(String(data=s))

    def poll(self):
        if self.ser is None:
            if self.port and time.monotonic() - getattr(self, "_tried", 0) > 2.0:
                self._tried = time.monotonic()
                self.open()
            return
        try:
            data = self.ser.read(512)
        except Exception as e:  # noqa: BLE001
            self.set_state(f"receiver read failed: {e}")
            self.ser = None
            return
        for typ, payload in self.parser.feed(data):
            if typ == LINK_STATS and len(payload) >= 3:
                self.lq = payload[2]                           # uplink link quality %
            elif typ == RC_CHANNELS and len(payload) >= 22:
                now = time.monotonic()
                if self.lq == 0:                                # receiver in failsafe
                    continue
                self.last_rc = now
                if now - self.last_pub < 1.0 / self.rate:
                    continue
                self.last_pub = now
                ch = unpack_channels(payload)
                j = Joy()
                j.header.stamp = self.get_clock().now().to_msg()
                j.header.frame_id = "rc"
                j.axes = [norm(c) for c in ch]
                b = []
                for c in ch[4:]:
                    x = norm(c)
                    b += [int(x > 0.5), int(x < -0.5)]
                j.buttons = b
                self.pub.publish(j)

    def report(self):
        if self.ser is None:
            return
        if time.monotonic() - self.last_rc > self.timeout:
            self.set_state("RC link: none (radio off, out of range or failsafe) - nothing sent")
        else:
            self.set_state(f"RC link: ok (link quality {self.lq if self.lq is not None else '?'}%)")


def main():
    rclpy.init()
    node = CrsfJoy()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
