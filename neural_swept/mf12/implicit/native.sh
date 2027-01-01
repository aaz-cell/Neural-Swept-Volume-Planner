#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
O="$PWD/results/mf12/implicit"
source "$O/ws/devel/setup.bash"
unset ROS_HOSTNAME ROS_NAMESPACE ROS_MASTER_URI
export ROS_IP=127.0.0.1 ROS_HOME="$O/ros_home" ROS_LOG_DIR="$O/logs"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
exec /usr/bin/python3 neural_swept/mf12/implicit/native.py "$@"
