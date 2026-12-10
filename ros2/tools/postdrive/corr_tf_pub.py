#!/usr/bin/env python3
"""During the VIGS pass of a drive: TF map -> odom from the loop-closed corrections (rtabmap_corrections.py).

    corr_tf_pub.py CORRECTIONS.json

For every EKF odom -> base_link transform the replayed recording publishes, publishes map -> odom with the same
stamp: the correction interpolated (x, y, yaw) between the RTAB-Map keyframes around that time (held at the ends).
VIGS (pose_frame:=map) then looks up its camera in map: the EKF's smooth motion, the lap-to-lap drift taken out.
"""
import bisect, json, math, sys
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage


class Pub(Node):
    def __init__(self, path):
        super().__init__("postdrive_map_odom")
        d = json.load(open(path))
        c = d["corrections"]
        if not c:
            raise SystemExit("no corrections in " + path)
        self.t = [r[0] for r in c]
        self.c = [r[1:] for r in c]
        self.last = -1.0
        self.n = 0
        self.pub = self.create_publisher(TFMessage, "/tf", QoSProfile(depth=100))
        self.create_subscription(TFMessage, "/tf", self.on_tf, QoSProfile(depth=100))

    def at(self, t):
        k = bisect.bisect_left(self.t, t)
        if k <= 0:
            return self.c[0]
        if k >= len(self.t):
            return self.c[-1]
        t0, t1 = self.t[k - 1], self.t[k]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        x0, y0, w0 = self.c[k - 1]
        x1, y1, w1 = self.c[k]
        dw = math.atan2(math.sin(w1 - w0), math.cos(w1 - w0))
        return [x0 + a * (x1 - x0), y0 + a * (y1 - y0), w0 + a * dw]

    def on_tf(self, msg):
        for tr in msg.transforms:
            if tr.header.frame_id.lstrip("/") != "odom" or tr.child_frame_id.lstrip("/") != "base_link":
                continue
            t = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
            if t <= self.last:
                continue
            self.last = t
            x, y, w = self.at(t)
            o = TransformStamped()
            o.header.stamp = tr.header.stamp
            o.header.frame_id = "map"
            o.child_frame_id = "odom"
            o.transform.translation.x, o.transform.translation.y = x, y
            o.transform.rotation.z, o.transform.rotation.w = math.sin(w / 2), math.cos(w / 2)
            self.pub.publish(TFMessage(transforms=[o]))
            self.n += 1


def main():
    rclpy.init()
    p = Pub(sys.argv[1])
    try:
        rclpy.spin(p)
    except KeyboardInterrupt:
        pass
    print(f"published map -> odom {p.n} times")


if __name__ == "__main__":
    main()
