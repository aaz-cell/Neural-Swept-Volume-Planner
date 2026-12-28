#!/bin/bash
# Original ROS methods only. Use an absolute local binding without changing MF1 artifacts.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$(realpath "${1:?output directory}")
mkdir -p "$out"
python3 - "$out/policy.yaml" <<'PY'
import json,sys,yaml
from pathlib import Path
p=json.loads(Path("neural_swept/mf2/calibration.json").read_text())
p['model']=str(Path('results/top2/shared.txt').resolve())
Path(sys.argv[1]).write_text(yaml.safe_dump(p))
PY
unset NS_MF_POLICY
MF_COMPARE_POLICY="$out/policy.yaml" bash neural_swept/compare_direct.sh results/top2/shared.txt results/top2/shared.txt >"$out/phase0.log" 2>&1
pair=$(head -1 "$out/phase0.log")
bash neural_swept/run.sh --config planner_experiments/config/neural_minco.yaml --datasets "$pair/regional/datasets.yaml" --seeds 1 --methods current_full --output "$out/original" >"$out/original.log" 2>&1
python3 planner_experiments/scripts/check_results.py "$out"/original/*
python3 neural_swept/mf2/ros_summary.py "$out"
