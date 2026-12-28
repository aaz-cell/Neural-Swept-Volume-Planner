#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=neural_swept/mf3
out=${MF3_OUT:-results/mf3}
g++ -O3 -std=c++17 -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include -fPIC -shared -Wl,-Bsymbolic "$d/${1:-infer}.cpp" isweep_planner/src/env/polygon_sdf.cpp -o "$out/${1:-infer}.so"
