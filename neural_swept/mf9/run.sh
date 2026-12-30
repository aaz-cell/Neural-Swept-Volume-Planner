#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
F=neural_swept/mf9
P=${P:-python3}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=${WORKERS:-32}
export PYTHONPATH="$PWD/$F:$PWD/neural_swept/mf8:$PWD/neural_swept/mf7:$PWD/neural_swept/mf6:$PWD/neural_swept/mf5:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-smoke}
[[ $mode == smoke || $mode == full ]] || exit 2
export MF9_OUT=${MF9_OUT:-"$PWD/results/mf9/$mode-$(date +%s)"}
export MF9_MODEL="$MF9_OUT/models" MPLCONFIGDIR="$MF9_OUT/mpl"
mkdir -p "$MF9_MODEL"
if [[ ! -e results/mf7/bounds7.so ]];then
 export MF7_OUT="$MF9_OUT/build" MF7_MODEL="$PWD/models/mf7" MF5_OUT="$MF9_OUT/build/m5" MF6_OUT="$MF9_OUT/build/m6" MF2_BUILD="$MF9_OUT/build/m2" MF3_OUT="$MF9_OUT/build/m3" MF4_OUT="$MF9_OUT/build/m4"
 mkdir -p "$MF3_OUT/data/E"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 bash neural_swept/mf2/build.sh
 bash neural_swept/mf3/build.sh
 bash neural_swept/mf3/native.sh contacts
 for lib in core events search;do bash neural_swept/mf4/build.sh "$lib";done
 for n in 5 6 7;do bash neural_swept/mf$n/build.sh;done
 for x in train val hard ID;do cp "results/mf7/$x.csv" "$MF7_OUT/";done
fi
stamp=$(sha256sum "$F"/*.cpp "$F"/*.py "$F"/drive/*.py "$F/run.sh" | sha256sum)
if [[ -e "$MF9_OUT/config" ]]; then
  [[ "$(cat "$MF9_OUT/config")" == "$mode $stamp" ]] || { echo "Use a fresh MF9_OUT for changed code"; exit 2; }
fi
echo "$mode $stamp" >"$MF9_OUT/config"
stage(){
 local file=$1; shift
 echo "$file $*" | tee -a "$MF9_OUT/log"
 "$P" -u "$F/$file.py" "$@" 2>&1 | tee -a "$MF9_OUT/log"
}
stage core9 1
stage oracle9 pilot 2
if [[ $mode == smoke ]]; then
 stage oracle9 train9 8
 stage oracle9 val9 4
 stage oracle9 hold9 4
 stage value9
 stage online9 smoke 2
 exit
fi
stage core9 80
stage oracle9 train9 220
stage oracle9 val9 50
stage oracle9 hold9 80
stage diagnose9
stage value9
stage online9 smoke 2
for tag in main:1000 cross:80 budget:25 seeds9:80 query:35 history:1000; do
 stage online9 "${tag%:*}" "${tag#*:}"
done
WORKERS=10 stage clock9
WORKERS=10 stage augment9
stage value9 aug
stage online9 ablate 45
WORKERS=16 stage fixed9
cp "$F"/{LICENSE-nav2,map_notice.txt} "$MF9_OUT/"
if [[ ! -f "$MF9_OUT/turtlebot3_world.pgm" ]];then
 if [[ -f results/mf9/turtlebot3_world.pgm ]];then
  cp results/mf9/turtlebot3_world.pgm "$MF9_OUT/"
 else
  curl -fL https://raw.githubusercontent.com/ros-navigation/navigation2/humble/nav2_bringup/maps/turtlebot3_world.pgm -o "$MF9_OUT/turtlebot3_world.pgm"
 fi
fi
WORKERS=10 stage factors9
WORKERS=6 stage drive/track9
stage online9 serial 15
g++ -shared -fPIC -O3 -std=c++17 "$F/encode9.cpp" -o "$MF9_OUT/encode9.so"
stage native9
for file in invariance9 frame9 check9 paired9 stats9 plots9 cases9 report9;do stage "$file";done
