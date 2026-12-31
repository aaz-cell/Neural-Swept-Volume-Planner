#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
cxx="${CXX:-g++}"
"$cxx" -std=c++17 -O3 -fPIC -shared neural_swept/mf10/astar.cpp -o "$O/compat/astar.so.tmp"
mv "$O/compat/astar.so.tmp" "$O/compat/astar.so"
cp -n "${MF11_INDEX:-results/mf10}/points.csv" "$O/compat/"
"$cxx" -std=c++17 -Wall -Wextra -pedantic -O3 -fPIC -shared -I/usr/include/eigen3 "$F/solid11.cpp" -o "$O/solid11.so.tmp"
mv "$O/solid11.so.tmp" "$O/solid11.so"
