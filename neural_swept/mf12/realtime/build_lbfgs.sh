#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
cd "$U"
printf '{ global: mf12_optimize; local: *; };\n' > "$R/build/lbfgs.map"
{
    git rev-parse HEAD
    sha256sum src/utils/include/utils/lbfgs.hpp
    set -x
    g++ -std=c++17 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -O3 -fPIC -fvisibility=hidden \
        -Isrc/utils/include -I/usr/include/eigen3 "$F/lbfgs.cpp" -shared \
        -Wl,--version-script="$R/build/lbfgs.map" -o "$R/libmf12_lbfgs.so"
    nm -D --defined-only "$R/libmf12_lbfgs.so"
    nm -C "$R/libmf12_lbfgs.so" | grep 'lbfgs_optimize'
    sha256sum "$R/libmf12_lbfgs.so"
} 2>&1 | tee "$R/logs/lbfgs_build.log"
