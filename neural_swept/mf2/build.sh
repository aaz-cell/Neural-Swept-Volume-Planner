#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=neural_swept/mf2
out=${MF2_BUILD:-results/mf2-build}
mkdir -p "$out"
flags=(-O3 -std=c++17 -I/opt/ros/noetic/include -I/usr/include/eigen3 -Iisweep_planner/include)
for name in bounds loss; do
 g++ "${flags[@]}" "$d/test_$name.cpp" -o "$out/test_$name"
 "$out/test_$name"
done
g++ "${flags[@]}" -fPIC -shared "$d/kernel.cpp" isweep_planner/src/env/polygon_sdf.cpp -o "$out/kernel.so"
g++ "${flags[@]}" -fPIC -shared neural_swept/minco_labels.cpp isweep_planner/src/env/polygon_sdf.cpp -o "$out/labels.so"
