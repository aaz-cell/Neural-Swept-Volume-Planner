#!/bin/bash
# 使用上次五地图任务定义，单种子对比残差与直接模型。两次均运行 neural_hybrid。
set -eo pipefail
cd "$(dirname "$0")/.."
src=${DATASETS_DIR:-neural_swept/benchmark}
model=${1:-results/direct/shared.txt}
test -s "$model"
export NS_CONFIG="$PWD/isweep_planner/config/minco_swept.yaml"
out=$(mktemp -d "$PWD/results/direct-pair-XXXXXXXX")
echo "$out"
variants=(residual direct)
if [[ -n ${2:-} ]]; then
  test -s "$2"
  variants=(direct regional)
fi
for variant in "${variants[@]}"; do
  d="$out/$variant"
  mkdir "$d"
  cp -r "$src"/maps "$src"/*.yaml "$d"
  export NS_MODEL="$PWD/results/v2/shared/shared.txt"
  if [[ $variant == direct ]]; then export NS_MODEL=$(realpath "$model"); fi
  if [[ $variant == regional ]]; then export NS_MODEL=$(realpath "$2"); fi
  unset NS_MF_POLICY
  if [[ $variant == regional && -n ${MF_COMPARE_POLICY:-} ]]; then
    export NS_MF_POLICY=$(realpath "$MF_COMPARE_POLICY")
    python3 - "$NS_MODEL" "$NS_MF_POLICY" <<'PYTHON'
import hashlib,sys,yaml
from pathlib import Path
model,policy=map(Path,sys.argv[1:])
config=yaml.safe_load(policy.read_text())
if config['model']!=str(model) or config['sha256']!=hashlib.sha256(model.read_bytes()).hexdigest():
    raise SystemExit('Calibration does not match Top-2 weights')
PYTHON
    cp "$NS_MF_POLICY" "$d/policy.yaml"
  fi
  sha256sum "$NS_MODEL" "$NS_CONFIG" > "$d/inputs.sha256"
  bash neural_swept/run.sh --config planner_experiments/config/neural_minco.yaml --datasets "$d/datasets.yaml" --seeds 1 --methods neural_hybrid --output "$d/batch" > "$d/run.log" 2>&1
  python3 planner_experiments/scripts/check_results.py "$d"/batch/*
done
python3 neural_swept/direct_report.py "$out"
if [[ -n ${2:-} ]]; then python3 neural_swept/critical_report.py "$out/regional"; fi
if [[ -n ${MF_COMPARE_POLICY:-} && -n ${2:-} ]]; then python3 neural_swept/mf_report.py "$out"; fi
