"""
Bench check of ackermann_mux + drive_gate, no hardware (run with the base NOT running):
    ./robocar26.sh python3 /ws/tests/gate_check.py
Starts the mux and the gate, sends fake commands, and checks what would go to the VESC.
"""
import os
import subprocess
import sys
import time

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from std_msgs.msg import Bool, Float32

# refuse to run next to a live stack (a second gate/mux would answer too)
rclpy.init()
_probe = rclpy.create_node("gate_check_probe")
time.sleep(2.0)
_live = {n for n, _ in _probe.get_node_names_and_namespaces()} & {"drive_gate", "ackermann_mux", "vesc_driver_node"}
_probe.destroy_node()
rclpy.shutdown()
if _live:
    sys.exit(f"stop the car stack first (still running: {sorted(_live)})")

car = os.path.join(subprocess.check_output(["ros2", "pkg", "prefix", "robocar26_bringup"], text=True).strip(),
                   "share/robocar26_bringup/config/car.yaml")
# the caps the gate really runs with (car.yaml changes while testing: 1.0 -> 0.2 -> 0.4 m/s): the checks follow them
import yaml  # noqa: E402
_g = yaml.safe_load(open(car))["drive_gate"]["ros__parameters"]
VMAX, RMAX, SMAX, VMIN = float(_g["max_speed"]), float(_g["max_reverse"]), float(_g["max_steer"]), float(_g.get("min_speed", 0.0))
V = round(VMAX, 3)                  # a speed the gate lets through as is
VLIM = round(max(VMIN, 0.75 * VMAX), 3)   # an obstacle limit below it (the gate never limits below min_speed)
VREV = round(min(0.3, RMAX), 3)
print(f"caps from car.yaml: forward {VMAX} m/s, reverse {RMAX} m/s, steer {SMAX} rad, min speed {VMIN} m/s")
procs = [
    subprocess.Popen(["ros2", "run", "ackermann_mux", "ackermann_mux", "--ros-args", "--params-file", car,
                      "-r", "ackermann_cmd:=ackermann_cmd_mux"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
    subprocess.Popen(["ros2", "run", "robocar26_bringup", "drive_gate", "--ros-args", "--params-file", car],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
]


class Check(Node):
    def __init__(self):
        super().__init__("gate_check")
        self.out = []
        self.create_subscription(AckermannDriveStamped, "ackermann_cmd", lambda m: self.out.append((time.monotonic(), m.drive.speed, m.drive.steering_angle)), 50)
        self.auto = self.create_publisher(AckermannDriveStamped, "drive_auto", 10)
        self.tele = self.create_publisher(AckermannDriveStamped, "drive_teleop", 10)
        self.estop = self.create_publisher(Bool, "estop", 10)
        self.limit = self.create_publisher(Float32, "speed_limit", 10)

    def send(self, pub, speed, steer, secs, extra=None):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            m = AckermannDriveStamped(); m.drive.speed = float(speed); m.drive.steering_angle = float(steer)
            pub.publish(m)
            if extra: extra()
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def last(self, secs=0.15):
        now = time.monotonic()
        recent = [o for o in self.out if now - o[0] <= secs]
        return recent[-1] if recent else None


rclpy.init()
n = Check()
results = []


def check(name, got, want_speed, want_steer):
    ok = got is not None and abs(got[1] - want_speed) < 1e-3 and abs(got[2] - want_steer) < 1e-3
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: speed {got[1] if got else None}, steer {got[2] if got else None}  (want {want_speed}, {want_steer})")


try:
    t_start = time.monotonic()                          # let the mux and gate start (ros2 run can take a while)
    while time.monotonic() - t_start < 15.0 and len(n.out) < 100:
        n.wait(0.2)
    n.wait(1.0)
    check("nobody driving -> stop", n.last(), 0.0, 0.0)
    rate_n = len(n.out); n.wait(1.0); rate = len(n.out) - rate_n
    results.append(40 <= rate <= 60); print(f"{'PASS' if 40 <= rate <= 60 else 'FAIL'}  gate sends {rate} commands/s (want ~50)")
    n.send(n.auto, V, 0.1, 0.5); check(f"autopilot {V} m/s", n.last(), V, 0.1)
    n.send(n.auto, 5.0, 1.0, 0.5); check("autopilot 5 m/s, 1 rad -> capped", n.last(), VMAX, SMAX)
    n.send(n.auto, -3.0, -1.0, 0.5); check("reverse 3 m/s -> capped", n.last(), -RMAX, -SMAX)
    n.send(n.auto, V, 0.0, 0.3, lambda: n.tele.publish(AckermannDriveStamped())); check("gamepad overrides autopilot", n.last(), 0.0, 0.0)
    n.send(n.auto, V, 0.0, 0.5, lambda: n.limit.publish(Float32(data=VLIM))); check(f"obstacle speed limit {VLIM}", n.last(), VLIM, 0.0)
    n.send(n.auto, V, 0.0, 0.8); check("speed limit gone stale -> normal", n.last(), V, 0.0)
    n.estop.publish(Bool(data=True)); n.send(n.auto, V, 0.2, 0.5); check("E-STOP", n.last(), 0.0, 0.2)
    n.estop.publish(Bool(data=False)); n.send(n.auto, V, 0.2, 0.5); check("e-stop released", n.last(), V, 0.2)
    t0 = time.monotonic(); n.wait(0.6)
    stopped = [o for o in n.out if o[0] > t0 and o[1] == 0.0]
    dt = stopped[0][0] - t0 if stopped else None
    ok = dt is not None and dt < 0.5; results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  commands stop -> car stops after {dt and round(dt, 2)} s (want < 0.5)")

    # second gate setting, as in car.launch.py: perception running -> forward only with a fresh speed limit
    procs[1].terminate()
    subprocess.run(["pkill", "-f", "lib/robocar26_bringup/drive_gate"])
    time.sleep(1.0)
    procs[1] = subprocess.Popen(["ros2", "run", "robocar26_bringup", "drive_gate", "--ros-args", "--params-file", car,
                                 "-p", "require_speed_limit:=true"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    n.wait(3.0)
    n.send(n.auto, V, 0.1, 0.6); check("require limit: no obstacle check -> forward blocked", n.last(), 0.0, 0.1)
    n.send(n.auto, -VREV, 0.0, 0.6); check("require limit: reverse still allowed", n.last(), -VREV, 0.0)
    n.send(n.auto, V, 0.0, 0.6, lambda: n.limit.publish(Float32(data=99.0))); check("require limit: clear (99) -> drives", n.last(), V, 0.0)
    n.send(n.auto, V, 0.0, 0.6, lambda: n.limit.publish(Float32(data=0.0))); check("require limit: obstacle stop (0) -> stops", n.last(), 0.0, 0.0)
    n.send(n.auto, V, 0.0, 1.0); check("require limit: obstacle node goes silent -> blocked again", n.last(), 0.0, 0.0)
finally:
    for p in procs:
        p.terminate()
    # `ros2 run` leaves the node itself running: stop those too
    subprocess.run(["pkill", "-f", "lib/robocar26_bringup/drive_gate|lib/ackermann_mux/ackermann_mux"])
    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)
