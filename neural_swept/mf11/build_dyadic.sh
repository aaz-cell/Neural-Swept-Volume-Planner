#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O3 -fPIC -fno-fast-math -ffp-contract=off -shared "$F/dyadic11.cpp" -o "$O/dyadic11.so.tmp"
mv "$O/dyadic11.so.tmp" "$O/dyadic11.so"
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O3 -fno-fast-math -ffp-contract=off -DAXIAL11 -fPIC -shared "$F/dyadic11.cpp" -o "$O/axial11.so.tmp"
mv "$O/axial11.so.tmp" "$O/axial11.so"
