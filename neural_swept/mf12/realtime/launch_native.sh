#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
source /opt/ros/noetic/setup.bash
source "$R/native/devel/setup.bash"
export ROS_HOME="$R/home/.ros" ROS_IP=127.0.0.1 ROS_HOSTNAME=127.0.0.1
unset ROS_MASTER_URI
export PATH=/usr/bin:/bin:/opt/ros/noetic/bin
cd "$R/native"
sha256sum --check "$R/official_sources.sha256" --quiet
sha256sum --check "$R/binaries.sha256" --quiet
exec /usr/bin/python3 "$F/launch_native.py"
