#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off -shared -fPIC "$F/outer_int11.cpp" -o "$O/outer_int11.so.tmp"
mv "$O/outer_int11.so.tmp" "$O/outer_int11.so"
