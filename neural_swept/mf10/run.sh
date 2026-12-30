#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
F=neural_swept/mf10
P=${P:-python3}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=${WORKERS:-32}
export PYTHONPATH="$PWD/$F:$PWD/neural_swept/mf9:$PWD/neural_swept/mf8:$PWD/neural_swept/mf7:$PWD/neural_swept/mf6:$PWD/neural_swept/mf5:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-smoke}
[[ $mode == smoke || $mode == full || $mode == offline ]] || exit 2
export MF9_OUT=${MF10_OUT:-"$PWD/results/mf10/run-$(date +%s)"}
[[ $(realpath -m "$MF9_OUT") != $(realpath results/mf10) && $(realpath -m "$MF9_OUT") != $(realpath results/mf9) ]] || exit 2
export MF10_MODEL="$MF9_OUT/models" MPLCONFIGDIR="$MF9_OUT/mpl"
export MF9_MODEL="$PWD/models/mf9"
mkdir -p "$MF10_MODEL"
echo "$MF9_OUT"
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
stamp=$(sha256sum "$F"/*.py "$F"/*.cpp "$F/run.sh" | sha256sum)
if [[ -e $MF9_OUT/config && $(cat "$MF9_OUT/config") != "$mode $stamp" ]];then echo 'New script or mode needs a new output path'; exit 2;fi
echo "$mode $stamp" >"$MF9_OUT/config"
git rev-parse HEAD >"$MF9_OUT/baseline.txt"
g++ -O3 -std=c++17 -fPIC -shared "$F/astar.cpp" -o "$MF9_OUT/astar.so"
stage(){
 echo "$*" |tee -a "$MF9_OUT/run.log"
 local key=$1;shift
 "$P" -u "$F/$key.py" "$@" 2>&1 |tee -a "$MF9_OUT/run.log"
}
if [[ $mode == smoke ]]; then
 stage oracle10 pilot 4
 stage oracle10 train 16
 stage oracle10 val 8
 stage learn10
 stage net10
 stage check10
 exit
fi
stage base10 20
if [[ $mode == offline ]];then stage download10 --offline;else stage download10;fi
stage maps10
stage public10 prep
stage public10 early
stage oracle10 pilot 8
stage oracle10 dev 400
stage oracle10 train 2000
stage oracle10 val 240
stage oracle10 test 500
stage learn10 --smoke
stage learn10
stage net10
stage check10 --audit
stage public10 public
stage bench10 paired 500
stage bench10 extra 56
stage public10 timed
stage public10 confirm
stage public10 transfer
stage public10 more
stage regression10
stage drive10
stage inspect10 500
stage shape10
stage window10
stage profile10
stage stats10
stage fig10
stage record10
stage export10
