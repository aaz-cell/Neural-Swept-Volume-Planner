#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
"${CXX:-g++}" -std=c++17 -Wall -Wextra -O2 -DAXIAL11 -fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off -shared -fPIC "$F/arith11.cpp" -o "$O/arith11.so"
MF11_TUBE=axial "$P" "$F/arithmetic11.py"
