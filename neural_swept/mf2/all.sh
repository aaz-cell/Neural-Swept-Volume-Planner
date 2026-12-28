#!/bin/bash
# Full paired ablation. Output folders must be new.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results
out=${1:-$(mktemp -d "$PWD/results/mf2-XXXXXXXX")}
mkdir -p "$out"
if [[ -e $out/clear || -e $out/formal || -e $out/phase0.log ]]; then echo "Use a new output directory" >&2; exit 2; fi
d=neural_swept/mf2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${CATKIN_WS:-$HOME/ns_catkin}/deps/py:$PWD/neural_swept:$PWD/$d:${PYTHONPATH:-}"
export MPLCONFIGDIR="$out/mpl" MF2_BUILD="$(realpath "$out")/build"
P=${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}
if [[ ! -x $P ]]; then P=python3; fi
echo "$out"
if [[ ${ROS_BASELINES:-1} == 1 ]]; then bash "$d/ros_baseline.sh" "$out"; fi
bash "$d/build.sh" 2>&1 | tee "$out/build.log"
"$P" "$d/test_mf2.py" 2>&1 | tee "$out/tests.log"
for suite in formal clear; do
 options=()
 if [[ $suite == clear ]]; then options=(--clear-endpoints --matched); fi
 "$P" "$d/run.py" "$out/$suite" --seeds "${SEEDS:-30}" --workers "${WORKERS:-12}" "${options[@]}" | tee "$out/$suite.log"
 if [[ $suite == formal ]]; then
  "$P" "$d/matched.py" "$out/$suite"
  "$P" "$d/holdout.py" "$out/$suite"
 fi
 "$P" "$d/report.py" "$out/$suite"
 "$P" "$d/diagnostics.py" "$out/$suite"
 "$P" "$d/figures.py" "$out/$suite"
done
sha256sum "$d"/*.{py,h,cpp,sh,json} results/top2/{shared.txt,best.pt} results/minco-data/minco.npz >"$out/inputs.sha256"
