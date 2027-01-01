#!/usr/bin/env bash
# Separate research Python and Noetic Python. No controller or robot launch files.
set -eo pipefail
cd "$(dirname "$0")/../.."
: "${DISPLAY:?Run from a graphical desktop with DISPLAY set}"
d=neural_swept/mf13/rviz
mkdir -p results/mf13/rviz
export ROS_HOME="$(mktemp -d "$PWD/results/mf13/rviz/session-XXXXXXXX")"
echo "Session: $ROS_HOME"
(
  source neural_swept/mf13/env.sh
  "$P" -u "$d/export13.py" "$ROS_HOME/replay.json"
)
source /opt/ros/noetic/setup.bash
unset ROS_HOSTNAME ROS_NAMESPACE ROS_IPV6 ROS_MASTER_URI
port=$(/usr/bin/python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
export ROS_IP=127.0.0.1 ROS_MASTER_URI="http://127.0.0.1:$port" ROS_LOCALHOST_ONLY=1
echo "ROS_MASTER_URI=$ROS_MASTER_URI"
rosmaster --core -p "$port" >"$ROS_HOME/master.log" 2>&1 &
master=$!
cleanup() {
  kill -TERM "$master" 2>/dev/null || true
  wait "$master" 2>/dev/null || true
}
trap cleanup EXIT
/usr/bin/python3 - <<'PY'
import os, time, xmlrpc.client
master=xmlrpc.client.ServerProxy(os.environ["ROS_MASTER_URI"])
for _ in range(100):
    try:
        if master.getPid('/mf13_check')[0] == 1:
            break
    except OSError:
        time.sleep(.05)
else:
    raise SystemExit("No private ROS master")
PY
/usr/bin/python3 -u "$d/viewer13.py" "$ROS_HOME/replay.json" "$@"
