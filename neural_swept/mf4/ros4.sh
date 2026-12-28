#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source "${CATKIN_WS:-$HOME/ns_catkin}/devel/setup.bash"
export LD_LIBRARY_PATH="${CATKIN_WS:-$HOME/ns_catkin}/deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export ROS_MASTER_URI=http://127.0.0.1:1 ROS_IP=127.0.0.1
export ROS_HOME="${MF4_OUT:-$PWD/results/mf4}/ros_home"
mkdir -p "$ROS_HOME"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for m in narrow_door l_corner s_channel rotation_channel;do
 /usr/bin/python3 planner_experiments/scripts/run_batch.py --config planner_experiments/config/experiment_smoke.yaml --tasks planner_experiments/tasks/bench_${m}_180.yaml --output "${MF4_OUT:-$PWD/results/mf4}/ros_$m" --methods current_full --task-ids task_001 --seeds 1 --resume
done
