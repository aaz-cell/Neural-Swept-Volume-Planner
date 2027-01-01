#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
O="$PWD/results/mf12/implicit"
L="$O/ws/src/utils/include/utils"
make -C "$L" -j3
echo '{ global: mf12_optimize; local: *; };' >"$O/lmbm.map"
g++ -O3 -std=c++17 -I"$L" -fPIC -shared neural_swept/mf12/implicit/optimize.cpp "$L"/lmbm{,_call,_main,_sub,_math}.o -Wl,--version-script="$O/lmbm.map" -Wl,-z,defs -lgfortran -o "$O/libmf12_lmbm.so"
