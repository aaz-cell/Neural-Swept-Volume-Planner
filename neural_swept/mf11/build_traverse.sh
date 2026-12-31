#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -pedantic -O3 -fPIC -shared -I/usr/include/eigen3 "$F/traverse11.cpp" -o "$O/traverse11.so.tmp"
mv "$O/traverse11.so.tmp" "$O/traverse11.so"
