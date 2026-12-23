#!/bin/bash
set -eo pipefail
cd "${CATKIN_WS:-$HOME/ns_catkin}"
source /opt/ros/noetic/setup.bash
export LD_LIBRARY_PATH="$PWD/deps/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export CPLUS_INCLUDE_PATH="$HOME/anaconda3/envs/lingbot-map/lib/python3.10/site-packages/include/cudnn_frontend/thirdparty:$PWD/deps/usr/include"
catkin_make -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3 -DNS_CXX17=ON -j2 "$@"
