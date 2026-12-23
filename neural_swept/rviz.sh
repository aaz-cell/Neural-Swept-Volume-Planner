#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
ws=${CATKIN_WS:-$HOME/ns_catkin}
source "$ws/devel/setup.bash"
export LD_LIBRARY_PATH="$ws/deps/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export ROS_IP=127.0.0.1 ROS_MASTER_URI=http://127.0.0.1:${NS_PORT:-19885} ROS_HOME="$PWD/results/rviz-$$" OMP_NUM_THREADS=2
mkdir -p "$ROS_HOME"
exec roslaunch -p "${NS_PORT:-19885}" isweep_planner neural.launch "$@"
