#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=neural_swept/mf5
export P=${P:-python3}
export WORKERS=${WORKERS:-12}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MF5_OUT=${MF5_OUT:-"$PWD/results/mf5-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$MF5_OUT"
export MF5_OUT="$(realpath "$MF5_OUT")"
export MF5_MODEL=${MF5_MODEL:-"$MF5_OUT/models"}
export MPLCONFIGDIR="$MF5_OUT/mpl"
export PYTHONPATH="$PWD/$d:$PWD/neural_swept/mf4:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:$HOME/ns_catkin/deps/py:${PYTHONPATH:-}"
mode=${1:-full}
case $mode in smoke|full) ;; *) echo 'Expected smoke or full'; exit 2;; esac
echo "MF5_OUT=$MF5_OUT"
lock="$MF5_OUT/config.sha"
signature="$(printf '%s ' "$mode"; sha256sum "$d"/*.py "$d"/*.sh | sha256sum)"
if [[ -f "$lock" && $(cat "$lock") != "$signature" ]]; then
 echo "Choose another MF5_OUT for different sources or mode"; exit 2
fi
printf '%s\n' "$signature" >"$lock"
if [[ ${REBUILD_BASE:-0} == 1 || ! -f results/mf4/events.so || ! -f results/mf3/contacts.so || ! -f results/mf2-build/kernel.so ]]; then
 export MF2_BUILD="$MF5_OUT/build2" MF3_OUT="$MF5_OUT/build3" MF4_OUT="$MF5_OUT/build4"
 mkdir -p "$MF3_OUT/data/E"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 bash neural_swept/mf2/build.sh
 bash neural_swept/mf3/build.sh
 bash neural_swept/mf3/native.sh contacts
 for name in core events search;do bash neural_swept/mf4/build.sh "$name";done
fi
bash "$d/build.sh" >"$MF5_OUT/build.log" 2>&1
run_stage() {
 local name=$1
 shift
 "$P" -u "$d/$name.py" "$@" 2>&1 | tee -a "$MF5_OUT/$name.log"
}
if [[ $mode == smoke ]];then
 run_stage oracle oracle:4 train:32 val:10 cal:10 test:4 ood:2
 run_stage learn 2 rank one two three graph blind cut near imit
 run_stage online
 run_stage check5
 exit
fi
run_stage base5
run_stage oracle oracle:96 train:640 val:96 cal:96 test:160 ood:64
run_stage learn 28 rank one two three graph blind cut near imit
run_stage online
run_stage check5
run_stage actions
run_stage bench
run_stage stats5
run_stage network_eval
run_stage confirm
run_stage runtime
run_stage differential
run_stage blocks
run_stage figures
run_stage report
