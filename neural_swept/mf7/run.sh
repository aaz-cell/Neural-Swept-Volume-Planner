#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export F=neural_swept/mf7
export P=${P:-python3} WORKERS=${WORKERS:-12} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MF7_OUT=${MF7_OUT:-"$PWD/results/mf7/run-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$MF7_OUT"
export MF7_OUT="$(realpath "$MF7_OUT")"
export MF7_MODEL="$MF7_OUT/models" MF5_OUT="$MF7_OUT/build5" MF5_MODEL="$PWD/models/mf5" MPLCONFIGDIR="$MF7_OUT/mpl"
export PYTHONPATH="$PWD/$F:$PWD/neural_swept/mf6:$PWD/neural_swept/mf5:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-smoke}
case "$mode" in smoke|full) ;; *) exit 2;; esac
echo "$MF7_OUT"
lock="$MF7_OUT/config.sha"
sig="$(printf '%s ' "$mode"; sha256sum "$F"/*.{sh,cpp,py} | sha256sum)"
if [[ -e "$lock" ]];then [[ "$(cat "$lock")" == "$sig" ]] || exit 2
elif [[ -e "$MF7_OUT/main.csv" ]];then exit 2;fi
echo "$sig" >"$lock"
if [[ ${REBUILD_BASE:-0} == 1 || ! -f results/mf4/events.so || ! -f results/mf3/contacts.so || ! -f results/mf2-build/kernel.so ]]; then
 export MF2_BUILD="$MF5_OUT/build2" MF3_OUT="$MF5_OUT/build3" MF4_OUT="$MF5_OUT/build4"
 mkdir -p "$MF3_OUT/data/E"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 bash neural_swept/mf2/build.sh
 bash neural_swept/mf3/build.sh
 bash neural_swept/mf3/native.sh contacts
 for name in core events search;do bash neural_swept/mf4/build.sh "$name";done
fi
bash neural_swept/mf5/build.sh
export MF6_OUT="$MF7_OUT/build6" MF6_MODEL="$PWD/models/mf6"
bash neural_swept/mf6/build.sh
bash "$F/build.sh"
stage(){ local script=$1; shift; "$P" -u "$F/$script.py" "$@" 2>&1 | tee -a "$MF7_OUT/$script.log"; }
if [[ $mode == smoke ]];then
 stage data7 4
 stage oracle7 smoke 15 1 1
 stage gate7 4
 stage diagnose7 3
 # Exercise training and inference on separate miniature splits.
 stage oracle7 train 40 1
 stage oracle7 val 12 1
 stage oracle7 ID 8 1
 stage oracle7 hard 8 1
 stage value7 base 2
 stage feedback7 30
 stage value7 Aug 2
 stage res7
 stage online7 check smoke:15
 exit
fi
stage data7 100
MF7_PILOT_V1=1 stage oracle7 smoke 15 1 1
MF7_PILOT_V1=1 stage oracle7 pilot 120 3 10
stage oracle7 pilot2 120 3 6
stage gate7 100
bash "$F/labels.sh" | tee -a "$MF7_OUT/labels.log"
stage value7 base 32
stage feedback7 500
stage value7 Aug 10
stage res7
stage online7 check smoke:15
bash "$F/measure.sh" | tee -a "$MF7_OUT/measure.log"
stage fast7
stage blind7
stage diagnose7 150
stage coverage7
stage special7
stage stats7
stage tables7
stage figures7
