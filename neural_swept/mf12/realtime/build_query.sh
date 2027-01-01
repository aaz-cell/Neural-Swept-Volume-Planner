#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
cd "$U"
sed -n '/^void sv_manager::updateBsplineTraj/,$p' src/swept_volume/src/swept_volume_manager.cpp > "$R/build/upstream_backend.inc"
grep -q gradientDescentBspline "$R/build/upstream_backend.inc"
printf '{ global: mf12_query; local: *; };\n' > "$R/build/exports.map"
{
    git show --no-patch --format=fuller
    sha256sum src/swept_volume/{include/swept_volume/swept_volume_manager.hpp,src/swept_volume_manager.cpp} src/utils/include/utils/shape.hpp
    g++ --version
    set -x
    g++ -std=c++17 -DNDEBUG -DEIGEN_DONT_PARALLELIZE -O3 -fPIC -fvisibility=hidden \
        -I"$F/compat" -Isrc/utils/include -Isrc/swept_volume/include -I/usr/include/eigen3 -I"$R/build" \
        "$F/query.cpp" -shared -Wl,--version-script="$R/build/exports.map" \
        -o "$R/libmf12_realtime.so"
    nm -D --defined-only "$R/libmf12_realtime.so"
    nm -C "$R/libmf12_realtime.so" | grep -E 'sv_manager::(gradientDescentBspline|getTrueSDFofBsplineSweptVolume|getSDFofBsplineSweptVolume)'
    sha256sum "$R/libmf12_realtime.so"
} 2>&1 | tee "$R/logs/query_build.log"
