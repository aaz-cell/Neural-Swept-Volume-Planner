#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -pedantic -O3 -fPIC -shared "$F/review11.cpp" -o "$O/review11.so.tmp"
mv "$O/review11.so.tmp" "$O/review11.so"
