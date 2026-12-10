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
timeout 15 ros2 daemon stop > /dev/null 2>&1   # it hung for minutes once (2026-12-09)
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
# NANO_CPU (PC cores, e.g. 0.95) and NANO_MEM (e.g. 3.5G): the driving nodes get only what the Jetson Orin Nano
# would leave them (6 Cortex-A78AE cores, 7.5 GB shared with the GPU, VIGS beside them). A PC core (Ryzen 9800X3D) runs
# the line finder 3.7x as fast as a Nano core (2.85 vs 10.6 ms, linebench, 2026-12-09), so 3.5 Nano cores ~ 0.95.
# The model (nn_sim) stays outside the cap: on the car it runs on the camera's chip.
if [ -n "${NANO_CPU:-}" ]; then
  UNIT=robocar-stack-$$
  setsid python3 "$HERE/../nn_sim.py" --model ~/models/robocar26_yolo11n_seg_256x416.onnx > "$OUT/nn_sim.log" 2>&1 &
  NN=$!
  setsid systemd-run --user --scope -q --unit=$UNIT -p TimeoutStopSec=5 -p CPUQuota=$(python3 -c "print(int(round(${NANO_CPU} * 100)))")% \
    -p MemoryMax=${NANO_MEM:-3.5G} -p MemorySwapMax=0 \
    ros2 launch "$HERE/sim_stack.launch.py" nav_params:="$PARAMS" nn:=false > "$OUT/stack.log" 2>&1 &
  STACK=$!                                    # (before the load sampler below: its $! is not the stack)
  echo "   (Nano cap: ${NANO_CPU} PC cores, ${NANO_MEM:-3.5G})"
  # every 5 s: CPU used (PC cores), time throttled by the cap, memory (nano_load.csv)
  ( CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/app.slice/$UNIT.scope
    for i in $(seq 30); do [ -d $CG ] && break; sleep 1; done
    echo "t_s,cpu_cores,throttled_frac,mem_mb" > "$OUT/nano_load.csv"
    pu=0; pt=0; t0=$(date +%s.%N); pw=$t0
    while [ -d $CG ]; do
      u=$(awk '/^usage_usec/{print $2}' $CG/cpu.stat); th=$(awk '/^throttled_usec/{print $2}' $CG/cpu.stat)
      m=$(cat $CG/memory.current); w=$(date +%s.%N)
      python3 -c "print('%.0f,%.3f,%.3f,%.0f' % ($w-$t0, ($u-$pu)/1e6/($w-$pw), ($th-$pt)/1e6/($w-$pw), $m/1e6))" >> "$OUT/nano_load.csv"
      pu=$u; pt=$th; pw=$w; sleep 5
    done ) &
else
  setsid ros2 launch "$HERE/sim_stack.launch.py" nav_params:="$PARAMS" > "$OUT/stack.log" 2>&1 &
  STACK=$!
fi
sleep 8
echo "== [$LABEL] $LAPS laps  $(date +%T)"
python3 "$HERE/run_laps.py" --laps "$LAPS" --out "$OUT" 2>&1 | tee "$OUT/run_laps.log" | grep -E "^lap|^ready|stuck|over|no /"
echo "== [$LABEL] shutting down  $(date +%T)"
if [ -n "${NANO_CPU:-}" ]; then              # what the capped stack used (CPU over the drive, memory peak)
  python3 - "$OUT/nano_load.csv" "${NANO_CPU}" > "$OUT/nano_cap.txt" 2>&1 <<'PY'
import sys, numpy as np
d = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=2)   # first row = since start
d = d.reshape(-1, 4)
print("cap %s PC cores: CPU mean %.2f, p95 %.2f cores; throttled %.2f s per s (mean, summed over threads); memory peak %.0f MB"
      % (sys.argv[2], d[:, 1].mean(), np.percentile(d[:, 1], 95), d[:, 2].mean(), d[:, 3].max()))
PY
  cat "$OUT/nano_cap.txt"
  kill -INT -- -$NN 2>/dev/null
fi
kill -INT -- -$STACK 2>/dev/null; sleep 3; kill -KILL -- -$STACK 2>/dev/null
# capped: everything left in the scope (a stack left running drove the next run's car too: 2026-12-09)
[ -n "${UNIT:-}" ] && timeout 20 systemctl --user kill -s KILL "$UNIT" 2>/dev/null
# timeout: `pub --once` waits for a subscriber, and after the first one Isaac has gone
for i in 1 2 3; do timeout 10 ros2 topic pub --once /sim/shutdown std_msgs/msg/Bool "{data: true}" > /dev/null 2>&1; done
for i in $(seq 60); do kill -0 $ISAAC 2>/dev/null || break; sleep 1; done
kill -0 $ISAAC 2>/dev/null && echo "!! Isaac still running after shutdown request"
[ -n "$ROUTER" ] && kill -INT -- -$ROUTER 2>/dev/null
python3 "$HERE/tools/bag_metrics.py" "$OUT/metrics" "$OUT/bag" 2>&1 | grep -v Warn | tail -1
echo "== [$LABEL] DONE  $(date +%T)"
