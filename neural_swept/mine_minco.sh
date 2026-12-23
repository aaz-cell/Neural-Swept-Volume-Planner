#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
out=$(realpath "${1:?output directory}")
mkdir -p "$out"
unset NS_MF_POLICY
python3 - "$out" <<'PY'
import sys,yaml
from pathlib import Path
out=Path(sys.argv[1]); exp=Path('planner_experiments').resolve()
entries=[]
for m in ['bench_s_channel_180','bench_rotation_channel_180','bench_random_obstacles_seed1','bench_l_corner_180']:
    task=yaml.safe_load((exp/'tasks'/f'{m}.yaml').read_text())
    task.update(robot_shape='l_shape',robot_yaml=str(exp/'config/robot_shapes/l_shape.yaml'),map_yaml=str(exp/f'maps/{m}/map.yaml'))
    (out/f'{m}.yaml').write_text(yaml.safe_dump(task))
    entries.append(dict(id=m,tasks=f'{m}.yaml',task_ids=['task_001','task_002']))
(out/'datasets.yaml').write_text(yaml.safe_dump(dict(datasets=entries)))
PY
export NS_CONFIG="$PWD/isweep_planner/config/minco_swept.yaml" NS_MODEL="$PWD/results/top2/shared.txt"
bash neural_swept/run.sh --config planner_experiments/config/neural_minco.yaml --datasets "$out/datasets.yaml" --seeds 7 --methods neural_hybrid --output "$out/batch" >"$out/run.log" 2>&1
