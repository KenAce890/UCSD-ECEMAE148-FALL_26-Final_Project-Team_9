#!/bin/bash
# The Python and C++ ekf_inputs side by side on the same recording; compares their outputs and CPU.
#   bash tests/ekf_inputs_compare.sh BAG [RATE] [SECONDS] [VO_TOPIC]
# BAG: a recording with /odom and /oak/imu/data, and VO_TOPIC (default /slam/odom; a bag without visual odometry can
# use /odometry/filtered: its poses exercise the same code). Runs in ROS domain 79, so it can run next to the car stack.
# Expect: /wheel/odom and /vo/odom 100 % identical. /imu/yaw differs a little: each node calibrates the gyro over its own
# 5 s window (wall clock) and the best-effort IMU stream drops different samples; Python against Python differs as much.
# 2026-12-09, dataset1, rate 0.5, 75 s, rmw_zenoh: wheel 3667/3667 and vo 515/515 identical; heading between the two
# 0.05 deg (Python vs Python 0.23 deg). CPU at rate 1 (PC): Python 0.114 cores, C++ 0.037.
BAG=$1; RATE=${2:-1.0}; DUR=${3:-60}; VO=${4:-/slam/odom}
[ -n "$BAG" ] || { sed -n 2,9p "$0"; exit 1; }
export ROS_DOMAIN_ID=79
Y=$(ros2 pkg prefix robocar26_localization)/share/robocar26_localization/config/ekf.yaml
PYB=$(ros2 pkg prefix robocar26_localization)/lib/robocar26_localization/ekf_inputs
CPB=$(ros2 pkg prefix robocar26_ekf_inputs)/lib/robocar26_ekf_inputs/ekf_inputs || exit 1
W=$(mktemp -d)
R="--ros-args --params-file $Y -r odom:=/odom -r oak/imu/data:=/oak/imu/data -r slam/odom:=/slam/odom -r __ns:="
$PYB ${R}/py > $W/py.log 2>&1 & PYN=$!
$CPB ${R}/cpp > $W/cpp.log 2>&1 & CPN=$!
sleep 4
ros2 bag record -o $W/out -s mcap /py/wheel/odom /py/imu/yaw /py/vo/odom /cpp/wheel/odom /cpp/imu/yaw /cpp/vo/odom \
  > $W/rec.log 2>&1 & REC=$!
sleep 4
tick() { awk '{print $14+$15}' /proc/$1/stat; }
a1=$(tick $PYN); b1=$(tick $CPN); t1=$(date +%s.%N)
REMAP=""; [ "$VO" != /slam/odom ] && REMAP="--remap $VO:=/slam/odom"
ros2 bag play "$BAG" --rate $RATE --playback-duration $DUR $REMAP > $W/play.log 2>&1
a2=$(tick $PYN); b2=$(tick $CPN); t2=$(date +%s.%N)
python3 -c "dt=$t2-$t1; hz=$(getconf CLK_TCK); print(f'CPU over {dt:.0f} s (cores): Python {($a2-$a1)/hz/dt:.4f}, C++ {($b2-$b1)/hz/dt:.4f}')"
sleep 2; kill -INT $REC; sleep 4; kill -INT $PYN $CPN; sleep 1
grep -h "gyro measured" $W/py.log $W/cpp.log | sed 's/.*\]: //'
[ -f $W/out/metadata.yaml ] || ros2 bag reindex $W/out -s mcap > /dev/null 2>&1
python3 - $W/out <<'EOF'
import sys, numpy as np, rosbag2_py
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
T = {"wheel/odom": Odometry, "vo/odom": Odometry, "imu/yaw": Imu}
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
d = {}
while r.has_next():
    topic, data, _ = r.read_next()
    who, name = topic.split("/", 2)[1:]
    m = deserialize_message(data, T[name]); st = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
    if name == "imu/yaw":
        v = [m.angular_velocity.z, m.angular_velocity_covariance[8]]
    else:
        tw = m.twist.twist; v = [tw.linear.x, tw.linear.y, tw.angular.z] + [m.twist.covariance[i] for i in (0, 7, 35)]
    d.setdefault(name, {}).setdefault(who, {})[st] = np.array(v)
ok = True
for name in T:
    py, cp = d.get(name, {}).get("py", {}), d.get(name, {}).get("cpp", {})
    common = sorted(set(py) & set(cp))
    if not py and not cp:
        print(f"{name}: no messages from either (the bag lacks this input): not checked"); continue
    if not common:
        print(f"{name}: Python {len(py)}, C++ {len(cp)} messages, none at the same stamp"); ok = False; continue
    diff = np.array([np.abs(py[s] - cp[s]) for s in common])
    same = np.mean((diff <= 1e-9).all(1)) * 100   # C++ and numpy round the last bit differently (~1e-17)
    print(f"{name}: Python {len(py)}, C++ {len(cp)}, same stamp {len(common)}, equal within 1e-9: {same:.1f} %, max diff {diff.max():.3g}")
    if name == "imu/yaw":
        a = np.array([py[s][0] for s in common]); b = np.array([cp[s][0] for s in common])
        print(f"   heading between the two over the run: {np.sum(a - b) / 50 * 57.3:.2f} deg")
    elif same < 100 or abs(len(py) - len(cp)) > max(3, 0.005 * len(py)):   # a message or two at start/stop
        ok = False
print("PASS" if ok else "FAIL: wheel/vo outputs differ")
EOF
rm -rf $W
