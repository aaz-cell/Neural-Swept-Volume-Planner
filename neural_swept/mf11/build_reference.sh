#!/usr/bin/env bash
# Optional upstream STOMP comparison. Does not install anything on the host.
set -euo pipefail
cd "$(dirname "$0")/../.."
source neural_swept/mf11/env.sh
id=b1a87c80f7338caae25a5c689b876da15492aa75
url="https://codeload.github.com/ros-industrial/stomp/tar.gz/$id"
archive="${STOMP_TAR:-$O/dependencies/stomp.b1a87c8.tar.gz}"
mkdir -p "$O/dependencies"
if [[ ! -e "$archive" ]];then
  curl --proto '=https' --fail --location --max-time 90 --retry 2 --output "$archive.part" "$url"
  mv "$archive.part" "$archive"
fi
echo "c7f547db27319458c467585afcdef934d000de618e0897e6a16f4f7d8ce517ca  $archive" | sha256sum -c -
tar xzf "$archive" -C "$O/dependencies" "stomp-$id/src" "stomp-$id/include" "stomp-$id/LICENSE"
up="$O/dependencies/stomp-$id"
inc="isweep_planner/include/isweep_planner/optimization/svsdf_backend/utils"
cxx="${CXX:-g++}"
flags=(-std=c++17 -O3 -DNDEBUG -fvisibility=hidden -fPIC -DEIGEN_DONT_PARALLELIZE -I"$up/include" -I/usr/include/eigen3)
for src in stomp utils;do
 "$cxx" "${flags[@]}" -c "$up/src/$src.cpp" -o "$up/$src.o"
done
"$cxx" "${flags[@]}" -I"$inc" "$F/reference11.cpp" "$up/"{stomp,utils}.o -shared -Wl,-z,defs -lconsole_bridge -o "$O/reference11.tmp.so"
mv "$O/reference11.tmp.so" "$O/reference11.so"
sha256sum "$up"/src/*.cpp "$up"/include/stomp/*.h "$inc/lbfgs.hpp" "$O/reference11.so" > "$O/dependencies/references.sha256"
