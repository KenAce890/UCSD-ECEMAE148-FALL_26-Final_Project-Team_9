#!/bin/bash
# robocar26 ROS 2 container on the Jetson (class image ucsd_robocar:stable + docker/Dockerfile, our workspace on the T7).
#
#   ./robocar26.sh            open a shell in the container (start it if needed)
#   ./robocar26.sh build      build our workspace (do this after changing code)
#   ./robocar26.sh car        everything so far: base + camera + EKF   (car usb:=2 until the USB 3 cable)
#   VIGS=1 ./robocar26.sh car the same + VIGS live splat (bench 2026-12-09: no cost to the driving loop)
#   ./robocar26.sh base       drive with the gamepad: VESC + gamepad + safety gate + wheel odometry
#   ./robocar26.sh record     record a drive to the T7 (/mnt/t7/robocar/bags), Ctrl+C to stop
#   ./robocar26.sh vigs       VIGS-Fusion live splats on the GPU (own container, max 2.2 GB); car must be running;
#                             saved to the T7 (/mnt/t7/robocar/splats/vigs/<date_time>/), packed to .splat.gz at Ctrl+C
#   ./robocar26.sh vigs-test  VIGS-Fusion on simulated laps (memory, cap, saving, drift)
#   VIGS_CPUS=4,5 VIGS_CPU_SHARES=256 ./robocar26.sh vigs   keep VIGS off the driving stack's cores (optional)
#   ./robocar26.sh stop       stop the container
#   ./robocar26.sh <command>  run any command inside, e.g. ./robocar26.sh ros2 topic list
set -e
IMG=robocar26:latest            # class image + our additions (docker/Dockerfile)
NAME=robocar26
WS="$(cd "$(dirname "$0")" && pwd)"

if ! docker image inspect $IMG >/dev/null 2>&1 || [ "$WS/docker/Dockerfile" -nt "$WS/.image_built" ]; then
  echo "building image $IMG (docker/Dockerfile)..."
  cp /etc/apt/trusted.gpg.d/jetson-ota-public.asc "$WS/docker/" 2>/dev/null || true   # NVIDIA Jetson repo key (cuVSLAM's CUDA)
  docker build -t $IMG "$WS/docker" && touch "$WS/.image_built"
  docker rm -f $NAME >/dev/null 2>&1 || true     # restart the container on the new image
fi

if [ "${1:-}" = stop ]; then
  # VIGS first, gently: SIGTERM -> run_vigs.sh -> VIGS saves latest.ply, packs it on the T7, exits (up to 30 s)
  docker stop -t 30 robocar26-vigs >/dev/null 2>&1 || true
  docker rm -f $NAME robocar26-vigs 2>/dev/null; exit
fi

# VIGS-Fusion (live splats) in its own container: GPU, capped at 2.2 GB so it can never starve the driving stack
if [ "${1:-}" = vigs ] || [ "${1:-}" = vigs-test ]; then
  VIMG=robocar26-vigs:latest
  if ! docker image inspect $VIMG >/dev/null 2>&1 || [ "$WS/docker/vigs/Dockerfile" -nt "$WS/.vigs_built" ] \
     || [ "$WS/docker/vigs/patch_vigs.py" -nt "$WS/.vigs_built" ]; then
    echo "building $VIMG (docker/vigs, 1-3 hours the first time)..."
    docker build -t $VIMG "$WS/docker/vigs" && touch "$WS/.vigs_built"
  fi
  if [ "$1" = vigs-test ]; then
    VCMD="python3 /ws/tests/vigs_sim_check.py"; VNAME=robocar26-vigs-test
  else
    VCMD="bash /ws/docker/vigs/run_vigs.sh ${*:2}"; VNAME=robocar26-vigs   # own T7 folder per run, packed at stop
  fi
  docker rm -f $VNAME >/dev/null 2>&1 || true
  exec docker run --rm --init --name $VNAME --net host --ipc host -v /etc/localtime:/etc/localtime:ro --runtime nvidia \
    --memory 2200m --memory-swap 2200m ${VIGS_CPUS:+--cpuset-cpus $VIGS_CPUS} ${VIGS_CPU_SHARES:+--cpu-shares $VIGS_CPU_SHARES} \
    -v "$WS":/ws:ro -v /mnt/t7/robocar:/data -e ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-26} -e CAP=${CAP:-1500000} -e VIGS_OUT=/data/vigs_sim \
    -e FASTRTPS_DEFAULT_PROFILES_FILE=/ws/fastdds.xml \
    $VIMG bash -c "source /opt/ros/jazzy/setup.bash && source /opt/vigs/ws/install/setup.bash && $VCMD"
fi

if ! docker ps --format '{{.Names}}' | grep -qx $NAME; then
  docker rm -f $NAME >/dev/null 2>&1 || true
  docker run -d --init --name $NAME --net host --ipc host -v /etc/localtime:/etc/localtime:ro --privileged --runtime nvidia \
    -v /dev:/dev -v /run/udev:/run/udev:ro \
    -v "$WS":/ws -v /mnt/t7/robocar:/data \
    $IMG sleep infinity >/dev/null
  echo "started container $NAME"
  [ -d "$WS/install" ] || docker exec $NAME bash -c "source /ws/env.sh && cd /ws && colcon build"
fi

TTY=-i; [ -t 0 ] && TTY=-it      # -t only when run from a real terminal

case "${1:-shell}" in
  shell) exec docker exec -it $NAME bash --rcfile /ws/env.sh -i ;;
  build) exec docker exec $TTY $NAME bash -c "source /ws/env.sh && cd /ws && colcon build" ;;
  car)
    if [ "${VIGS:-0}" = 1 ]; then   # live splat alongside; stopped gently (saved + packed on the T7) when the car stops
      "$0" vigs > /mnt/t7/robocar/splats/vigs_last_run.log 2>&1 &
      trap 'docker stop -t 30 robocar26-vigs >/dev/null 2>&1; echo "VIGS stopped, splat saved (see /mnt/t7/robocar/splats/vigs/)"' EXIT
      docker exec $TTY $NAME bash -c "source /ws/env.sh && ros2 launch robocar26_bringup car.launch.py ${*:2}" || true
      exit
    fi
    exec docker exec $TTY $NAME bash -c "source /ws/env.sh && ros2 launch robocar26_bringup car.launch.py ${*:2}" ;;
  record) exec docker exec $TTY $NAME bash -c "source /ws/env.sh && /ws/record.sh ${*:2}" ;;
  base)  exec docker exec $TTY $NAME bash -c "source /ws/env.sh && ros2 launch robocar26_bringup base.launch.py ${*:2}" ;;
  *)     exec docker exec $TTY $NAME bash -c "source /ws/env.sh && $*" ;;
esac
