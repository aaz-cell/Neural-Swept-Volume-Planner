#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
F=neural_swept/mf6
export P=${P:-python3} WORKERS=${WORKERS:-12} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MF6_OUT=${MF6_OUT:-"$PWD/results/mf6/run-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$MF6_OUT"
export MF6_OUT="$(realpath "$MF6_OUT")"
export MF6_MODEL="$MF6_OUT/models" MF5_OUT="$MF6_OUT/build5" MF5_MODEL="$PWD/models/mf5" MPLCONFIGDIR="$MF6_OUT/mpl"
export PYTHONPATH="$PWD/$F:$PWD/neural_swept/mf5:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-smoke}
case "$mode" in smoke|full) ;; *) exit 2;; esac
echo "$MF6_OUT"
lock="$MF6_OUT/config.sha"
sig="$(printf '%s ' "$mode"; sha256sum "$F"/*.{sh,cpp,py} | sha256sum)"
if [[ -e "$lock" ]];then [[ "$(cat "$lock")" == "$sig" ]] || exit 2
elif [[ -e "$MF6_OUT/main.csv" ]];then exit 2;fi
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
bash "$F/build.sh"
stage(){ local script=$1; shift; "$P" -u "$F/$script.py" "$@" 2>&1 | tee -a "$MF6_OUT/$script.log"; }
if [[ $mode == smoke ]];then
 stage experiments oracle 4 0
 stage teacher6 smoke:12 train:24 val:12 test:8
 stage train6 smoke
 stage train6 2 N2 N1 N3 N4 Dual Primal KKT Gap
 stage teacher6 augment:12
 stage train6 2 Aug
 stage experiments main 4 1
 stage check6
 exit
fi
stage dual6
stage experiments oracle 160 0
stage teacher6 smoke:12 train:2000 val:300 test:500
stage train6 smoke
stage train6 24 N2 N1 N3 N4 Dual Primal KKT Gap
stage teacher6 augment:500
stage train6 8 Aug
stage train6 eval
stage check6
stage experiments main 500 60
stage experiments grid 80 0
stage experiments trigger 160 0
stage experiments loss 160 0
stage experiments clock 160 48
stage experiments confirm 200 50
WORKERS=1 stage experiments serial 100 24
stage experiments gates 500 60
stage replay6
stage stats6
stage figures6
