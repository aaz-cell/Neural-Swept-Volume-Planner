#!/usr/bin/env bash
set -eo pipefail
source neural_swept/mf12/replay/env.sh
F=neural_swept/mf12/realtime
R=results/mf12/realtime
mkdir -p "$R/build" "$R/logs"
taskset -c 5 g++ -std=c++17 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -O3 -I/usr/include/eigen3 \
    "$F/check_curves.cpp" -o "$R/build/check_curves"
taskset -c 5 "$MF12_REPLAY_PYTHON" -B "$F/check_curves.py" | tee "$R/logs/curve_errors.log"
