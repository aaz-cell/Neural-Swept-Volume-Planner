#!/usr/bin/env bash
# Set MF3_OUT to an existing run only to resume the same experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=neural_swept/mf3
export P=${P:-python3} MF3_OUT=${MF3_OUT:-"$PWD/results/mf3-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$MF3_OUT"
export MF3_OUT="$(realpath "$MF3_OUT")"
export MF2_BUILD="$MF3_OUT/mf2-build"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/$d:$PWD/neural_swept/mf2:$PWD/neural_swept:$MF3_OUT/deps:$PWD/results/mf3/deps:${PYTHONPATH:-}"
export MPLCONFIGDIR="$MF3_OUT/mpl"
echo "$MF3_OUT"
"$P" -c 'import torch, scipy, matplotlib, shapely, yaml; assert hasattr(shapely,"voronoi_polygons")'
"$P" -c 'import osqp; assert osqp.__version__.startswith("1.")' || "$P" -m pip install --no-deps --target "$MF3_OUT/deps" osqp==1.0.5
if [[ ! -e results/labels.so ]]; then bash neural_swept/build.sh; fi
if [[ ${REUSE_BUILD:-0} != 1 ]]; then
bash neural_swept/mf2/build.sh
bash "$d/build.sh"
bash "$d/native.sh"
bash "$d/native.sh" contacts
fi
run() { "$P" "$d/$1.py" "${@:2}"; }
if [[ ${1:-full} == smoke ]]; then
 run data3 pilot
 run train pilot E 10 --resume
 mkdir -p "$MF3_OUT/data/E"
 for f in weights.txt margin.txt; do cp -n "$d/model/$f" "$MF3_OUT/data/E/"; done
 run check
 exit
fi
run base
"$MF3_OUT/geo_bench" >"$MF3_OUT/geo.csv"
run data3 pilot
run train pilot E 10 --resume
bash "$d/train_all.sh"
run accuracy
run global_test
run bench
if "$P" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())';then run bench gpu | tee "$MF3_OUT/gpu.log";fi
run check | tee "$MF3_OUT/check.log"
run audit | tee "$MF3_OUT/audit.log"
run study | tee "$MF3_OUT/study.log"
run report | tee "$MF3_OUT/report.log"
run transfer
run short
run holdout
run figures
run evidence
