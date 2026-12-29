#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
out=${MF6_OUT:-results/mf6}
mkdir -p "$out"
g++ -std=c++17 -O3 -fPIC -shared -Wl,-Bsymbolic -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include neural_swept/mf6/proof.cpp isweep_planner/src/env/polygon_sdf.cpp -o "$out/proof.so"
