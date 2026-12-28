#!/bin/bash
# Full by default. For repeat runs export MF4_OUT explicitly.
set -eo pipefail
cd "$(dirname "$0")/../.."
export P=${P:-python3}
d=neural_swept/mf4
export MF4_OUT=${MF4_OUT:-"$PWD/results/mf4-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$MF4_OUT"
export MF4_OUT="$(realpath "$MF4_OUT")"
mode=${1:-full}
case "$mode" in smoke|full) ;; *) echo "Expected smoke or full" >&2; exit 2;; esac
if [[ -f "$MF4_OUT/run.mode" && $(cat "$MF4_OUT/run.mode") != "$mode" ]]; then
 echo "Use separate MF4_OUT paths for smoke and full training." >&2
 exit 2
fi
printf '%s\n' "$mode" > "$MF4_OUT/run.mode"
export MF4_MODEL=${MF4_MODEL:-"$MF4_OUT/models"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$MF4_OUT/mpl"
export PYTHONPATH="$PWD/$d:$PWD/neural_swept/mf3:$PWD/neural_swept/mf2:$PWD/neural_swept:$PWD/results/mf3/deps:${PYTHONPATH:-}"
echo "$MF4_OUT"
"$P" -c 'import numpy, scipy, osqp, torch, matplotlib, shapely; assert hasattr(shapely,"voronoi_polygons")'
if [[ ${REUSE_MF3:-0} != 1 ]]; then
 export MF3_OUT="$MF4_OUT/mf3"
 export MF2_BUILD="$MF4_OUT/mf2build"
 mkdir -p "$MF3_OUT/data/E"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 if [[ ${SKIP_BUILD:-0} != 1 ]];then
  bash neural_swept/mf2/build.sh
  bash neural_swept/mf3/build.sh
  bash neural_swept/mf3/native.sh contacts
 fi
 if [[ -f results/mf3/data/split3.npz ]];then
  for i in 0 1 2 3;do test -e "$MF3_OUT/data/split$i.npz" || ln -s "$PWD/results/mf3/data/split$i.npz" "$MF3_OUT/data/split$i.npz";done
 else
  "$P" neural_swept/mf3/data3.py data
 fi
fi
if [[ ${SKIP_BUILD:-0} != 1 ]];then
 pids=()
 for name in core search events threshold;do
  bash "$d/build.sh" "$name" >"$MF4_OUT/build_$name.log" 2>&1 &
  pids+=($!)
 done
 for pid in "${pids[@]}"; do wait "$pid"; done
fi
set -o pipefail
run4() {
 local key=$1
 shift
 "$P" "$d/$key.py" "$@" 2>&1 | tee -a "$MF4_OUT/$key.log"
}
run4 data4
if [[ ${1:-full} == smoke ]];then
 mkdir -p "$MF4_MODEL"
 for key in A B C D E; do "$P" "$d/time_net.py" "$key" 2;done
 run4 check4
 run4 study4 pilot
 exit
fi
run4 common4
run4 b0
bash "$d/train.sh" | tee -a "$MF4_OUT/train.log"
run4 eval4
run4 threshold4
run4 check4
run4 study4 pilot paired deadline length ablation
run4 compact
run4 refine4
run4 final4
run4 strict4
run4 validate4
run4 review4
run4 stats4
run4 plots4
if [[ ${RUN_ROS:-0} == 1 ]];then bash "$d/ros4.sh" | tee -a "$MF4_OUT/ros.log";fi
run4 manifest4
