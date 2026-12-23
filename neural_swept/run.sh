#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "${CATKIN_WS:-$HOME/ns_catkin}/devel/setup.bash"
export LD_LIBRARY_PATH="${CATKIN_WS:-$HOME/ns_catkin}/deps/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export ROS_HOME="$PWD/results/ros-$$" ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:19873
mkdir -p "$ROS_HOME"
exec /usr/bin/python3 planner_experiments/scripts/run_batch.py "$@"
