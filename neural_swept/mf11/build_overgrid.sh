#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off -shared -fPIC "$F/overgrid11.cpp" -o "$O/overgrid11.so.tmp"
mv "$O/overgrid11.so.tmp" "$O/overgrid11.so"
