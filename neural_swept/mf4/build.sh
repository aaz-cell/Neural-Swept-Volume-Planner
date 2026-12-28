#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${MF4_OUT:-results/mf4}
mkdir -p "$out"
g++ -std=c++17 -O3 -fPIC -shared -Wl,-Bsymbolic -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include neural_swept/mf4/"$1".cpp isweep_planner/src/env/polygon_sdf.cpp -o "$out/$1.so"
