#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -pedantic -O3 -fPIC -fvisibility=hidden -shared -I/usr/include/eigen3 "$F/subcover11.cpp" -o "$O/subcover11.tmp.so"
mv "$O/subcover11.tmp.so" "$O/subcover11.so"
