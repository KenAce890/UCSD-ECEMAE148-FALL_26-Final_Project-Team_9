#!/usr/bin/env bash
# One sim experiment: Isaac Sim car (Windows) + our stack (WSL) with a given navigation.yaml, N laps, metrics.
#   run_setting.sh LABEL NAV_PARAMS.yaml [LAPS] [-- extra robocar_isaac.py args, e.g. --people 15 --start-s 12]
# Out: ~/sim_runs/LABEL/{laps.json, metrics/metrics.json, bag/, isaac.log, stack.log, navigation.yaml, git.txt}
# Needs WSL mirrored networking (.wslconfig networkingMode=mirrored), rmw_zenoh_cpp in WSL, and WSL's clock on the
# Windows clock (chrony on /dev/ptp_hyperv): Isaac stamps messages with Windows time. See ../ISAAC_SIM.md.
# (no set -u: the ROS setup files use unset variables)
LABEL=$1; PARAMS=$2; LAPS=${3:-5}; shift $(( $# >= 3 ? 3 : $# )); [ "${1:-}" = "--" ] && shift
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../sim_env.sh" > /dev/null
[ "$ROS_DOMAIN_ID" = "26" ] && { echo "domain 26 is the real car's"; exit 1; }
OUT=~/sim_runs/$LABEL; mkdir -p "$OUT"
cp "$PARAMS" "$OUT/navigation.yaml"; (cd "$HERE" && git log -1 --format="%H %s" && git status --short) > "$OUT/git.txt"
WINOUT=$(wslpath -w "$OUT")
SCRIPT='\\wsl.localhost\Ubuntu-24.04'$(echo "$HERE/robocar_isaac.py" | tr / '\\')
ros2 daemon stop > /dev/null 2>&1
if ! ss -ltn | grep -q "127.0.0.1:7447 "; then
  ZENOH_CONFIG_OVERRIDE="$ZENOH_ROUTER_CONFIG_OVERRIDE" setsid ros2 run rmw_zenoh_cpp rmw_zenohd > "$OUT/zenohd.log" 2>&1 &
  ROUTER=$!; sleep 2
fi
echo "== [$LABEL] Isaac Sim  $(date +%T)"
(cd /mnt/c && cmd.exe /c "C:\\isaacsim\\python.bat $SCRIPT --headless --domain $ROS_DOMAIN_ID $*" > "$OUT/isaac.log" 2>&1) &
ISAAC=$!
if ! python3 "$HERE/wait_topic.py" /sim/status 240 > /dev/null 2>&1; then
  echo "!! no /sim/status after 240 s (see $OUT/isaac.log)"; kill $ISAAC 2>/dev/null
  [ -n "$ROUTER" ] && kill -INT -- -$ROUTER 2>/dev/null; exit 1
fi
echo "== [$LABEL] stack ($PARAMS)  $(date +%T)"
setsid ros2 launch "$HERE/sim_stack.launch.py" nav_params:="$PARAMS" > "$OUT/stack.log" 2>&1 &
STACK=$!
sleep 8
echo "== [$LABEL] $LAPS laps  $(date +%T)"
python3 "$HERE/run_laps.py" --laps "$LAPS" --out "$OUT" 2>&1 | tee "$OUT/run_laps.log" | grep -E "^lap|^ready|stuck|over|no /"
echo "== [$LABEL] shutting down  $(date +%T)"
kill -INT -- -$STACK 2>/dev/null; sleep 3; kill -KILL -- -$STACK 2>/dev/null
# timeout: `pub --once` waits for a subscriber, and after the first one Isaac has gone
for i in 1 2 3; do timeout 10 ros2 topic pub --once /sim/shutdown std_msgs/msg/Bool "{data: true}" > /dev/null 2>&1; done
for i in $(seq 60); do kill -0 $ISAAC 2>/dev/null || break; sleep 1; done
kill -0 $ISAAC 2>/dev/null && echo "!! Isaac still running after shutdown request"
[ -n "$ROUTER" ] && kill -INT -- -$ROUTER 2>/dev/null
python3 "$HERE/tools/bag_metrics.py" "$OUT/metrics" "$OUT/bag" 2>&1 | grep -v Warn | tail -1
echo "== [$LABEL] DONE  $(date +%T)"
