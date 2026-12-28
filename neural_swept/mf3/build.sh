#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=neural_swept/mf3
out=${MF3_OUT:-results/mf3}
mkdir -p "$out"
flags=(-std=c++17 -O3 -I/usr/include/eigen3 -I/opt/ros/noetic/include -Iisweep_planner/include)
g++ "${flags[@]}" "$d/geo_bench.cpp" isweep_planner/src/env/polygon_sdf.cpp -o "$out/geo_bench"
if [[ ${1:-} != bench ]];then
 g++ "${flags[@]}" -fPIC -shared -Wl,-Bsymbolic "$d/local.cpp" isweep_planner/src/env/polygon_sdf.cpp -o "$out/local.so"
fi
