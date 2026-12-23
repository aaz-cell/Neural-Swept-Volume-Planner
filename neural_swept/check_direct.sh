#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/direct}
data=${2:-results/v2/shared}
export PYTHONPATH="${CATKIN_WS:-$HOME/ns_catkin}/deps/py:${PYTHONPATH:-}"
flags=(-std=c++14 -O3 -I/usr/include/eigen3 -Iisweep_planner/include)
g++ "${flags[@]}" neural_swept/direct_check.cpp -o "$out/direct_check"
"$out/direct_check" "$out/shared.txt"
g++ "${flags[@]}" -shared -fPIC neural_swept/dual_check.cpp isweep_planner/src/env/polygon_sdf.cpp -o "$out/dual_check.so"
DUAL_CHECK_SO="$out/dual_check.so" "${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}" neural_swept/dual_check.py "$out" "$data"
