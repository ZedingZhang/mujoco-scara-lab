#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
prefix="$PWD/.venv/ros7"
python="$PWD/.venv/bin/python"
if [[ -d "$prefix/lib/python3.12/site-packages/rclpy" ]]; then
    export PYTHONPATH="$prefix/lib/python3.12/site-packages:$prefix${PYTHONPATH:+:$PYTHONPATH}"
    export AMENT_PREFIX_PATH="$prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
    libs=$(printf '%s:' "$prefix"/ros_*.libs)
    export LD_LIBRARY_PATH="$prefix/lib:$prefix/lib64:${libs%:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-87}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DISTRO=jazzy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
case "${1:-}" in
    test) export SCARA_ROS_TEST=1 ROS_DOMAIN_ID="${SCARA_TEST_DOMAIN:-88}"; exec "$python" -m unittest -v ;;
    policy) exec "$python" ros_policy.py ;;
    client) shift; exec "$python" deployment.py "$@" ;;
    *) client=deployment.py
       if [[ "${1:-}" == transfer ]]; then client=transfer.py; shift; fi
       if [[ "${1:-}" == dryrun ]]; then client=dryrun.py; shift; fi
       "$python" ros_policy.py &
       server=$!
       cleanup() { kill -TERM "$server" 2>/dev/null || true; wait "$server" || true; }
       trap cleanup EXIT
       "$python" "$client" "$@" ;;
esac
