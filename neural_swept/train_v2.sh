#!/bin/bash
# 正式训练总计 20,000 个独立运动组，纯 CPU 机器设置 DEVICE=cpu。
set -eo pipefail
cd "$(dirname "$0")/.."
py=${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}
export PYTHONPATH="${CATKIN_WS:-$HOME/ns_catkin}/deps/py:${PYTHONPATH:-}"
out=${1:-results/v2/shared}
bash neural_swept/build.sh
g++ -O3 -std=c++14 -shared -fPIC -I/usr/include/eigen3 -Iisweep_planner/include neural_swept/dual_check.cpp isweep_planner/src/env/polygon_sdf.cpp -o results/dual_check.so
OPENBLAS_NUM_THREADS=1 "$py" neural_swept/multidata.py "$out" --workers "${WORKERS:-12}"
"$py" neural_swept/multitrain.py "$out" --device "${DEVICE:-cuda}"
"$py" neural_swept/dual_check.py "$out"
