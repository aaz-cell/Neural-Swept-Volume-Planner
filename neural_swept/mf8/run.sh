#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
F=neural_swept/mf8
P=${P:-python3}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 WORKERS=${WORKERS:-20}
export PYTHONPATH="$PWD/$F:$PWD/neural_swept/mf7:$PWD/neural_swept/mf6:$PWD/neural_swept/mf5:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-smoke}
[[ $mode == smoke || $mode == full ]] || exit 2
export MF8_OUT=${MF8_OUT:-"$PWD/results/mf8/$mode-$(date +%s)"}
export MF8_MODEL="$MF8_OUT/models" MPLCONFIGDIR="$MF8_OUT/mpl"
mkdir -p "$MF8_MODEL"
if [[ ! -e results/mf7/bounds7.so ]];then
 export MF7_OUT="$MF8_OUT/build" MF7_MODEL="$PWD/models/mf7" MF5_OUT="$MF8_OUT/build/m5" MF6_OUT="$MF8_OUT/build/m6" MF2_BUILD="$MF8_OUT/build/m2" MF3_OUT="$MF8_OUT/build/m3" MF4_OUT="$MF8_OUT/build/m4"
 mkdir -p "$MF3_OUT/data/E"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 bash neural_swept/mf2/build.sh
 bash neural_swept/mf3/build.sh
 bash neural_swept/mf3/native.sh contacts
 for lib in core events search;do bash neural_swept/mf4/build.sh "$lib";done
 for n in 5 6 7;do bash neural_swept/mf$n/build.sh;done
 for x in train val hard ID;do cp "results/mf7/$x.csv" "$MF7_OUT/";done
fi
stamp=$(sha256sum "$F"/*.py "$F/run.sh" | sha256sum)
if [[ -e "$MF8_OUT/config" ]];then [[ "$(cat "$MF8_OUT/config")" == "$mode $stamp" ]] || exit 2;fi
echo "$mode $stamp" > "$MF8_OUT/config"
stage(){ local file=$1;shift; "$P" -u "$F/$file.py" "$@" 2>&1 | tee -a "$MF8_OUT/log"; }
stage base8
stage policy8 smoke
if [[ $mode == smoke ]];then
 stage policy8 teacher 48
 stage learn8
 stage check8
 stage online8 smoke 1
 exit
fi
stage policy8 oracle
stage policy8 teacher 1000
stage learn8
stage check8
stage online8 main 1000
stage online8 full 80
stage online8 clock 30
stage online8 extra 30
stage online8 seed 50
stage online8 confirm 300
stage repeat8
stage detail8
stage invariance8
stage sweep8
for x in control longtest final;do stage control8 "$x";done
stage feedback8
stage learned8
stage stats8
stage plot8
stage report8
