#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
out=${1:-results/top2}
g++ -std=c++17 -O3 -shared -fPIC -I/usr/include/eigen3 -Iisweep_planner/include neural_swept/topk_check.cpp -o "$out/topk_check.so"
PYTHONPATH="$HOME/ns_catkin/deps/py:${PYTHONPATH:-}" "${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}" neural_swept/topk_check.py "$out" "${2:-results/v2/shared/dual.npz}" "${3:-results/minco-data/minco.npz}"
