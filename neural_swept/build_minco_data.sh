#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
g++ -O3 -std=c++17 -fPIC -shared -I/usr/include/eigen3 -Iisweep_planner/include neural_swept/minco_labels.cpp isweep_planner/src/env/polygon_sdf.cpp -o results/minco_labels.so
export OPENBLAS_NUM_THREADS=1 PYTHONPATH="$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
"${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}" neural_swept/minco_data.py "$@"
