#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
out=${MF7_OUT:-results/mf7}
mkdir -p "$out"
g++ -std=c++17 -O3 -fPIC -shared -Wl,-Bsymbolic -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include neural_swept/mf7/bounds7.cpp isweep_planner/src/env/polygon_sdf.cpp -o "$out/bounds7.so"
