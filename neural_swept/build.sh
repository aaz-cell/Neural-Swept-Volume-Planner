#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p results
g++ -O3 -std=c++14 -shared -fPIC -I/usr/include/eigen3 -Iisweep_planner/include neural_swept/labels.cpp isweep_planner/src/env/polygon_sdf.cpp -o results/labels.so
