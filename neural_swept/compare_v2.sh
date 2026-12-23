#!/bin/bash
# 同一组原仓库地图、相同种子，独立目录保留所有成功与失败。
set -eo pipefail
cd "$(dirname "$0")/.."
export NS_CONFIG="$PWD/isweep_planner/config/minco_swept.yaml"
export NS_MODEL="${NS_MODEL:-$PWD/results/v2/shared/shared.txt}"
test -s "$NS_MODEL"
out=$(mktemp -d "$PWD/results/v2/study-XXXXXXXX")
echo "$out"
python3 neural_swept/scenes.py "$out/maps"
python3 - "$out" <<'PY'
import sys,yaml
from pathlib import Path
d=Path(sys.argv[1]);exp=Path('planner_experiments').resolve()
entries=[dict(tasks='maps/test/tasks.yaml',id='test')]
for name,shape in [('bench_random_obstacles_seed1','t_shape'),('bench_dual_route','l_shape'),('bench_narrow_door_180','long_rectangle'),('bench_l_corner_180','circle')]:
 a=yaml.safe_load((exp/'tasks'/f'{name}.yaml').read_text())
 a.update(robot_shape=shape,robot_yaml=str(exp/f'config/robot_shapes/{shape}.yaml'),map_yaml=str(exp/f'maps/{name}/map.yaml'))
 (d/f'{name}.yaml').write_text(yaml.safe_dump(a))
 entries.append(dict(tasks=f'{name}.yaml',id=name,task_ids=['task_001']))
(d/'datasets.yaml').write_text(yaml.safe_dump(dict(datasets=entries)))
PY
sha256sum "$NS_CONFIG" "$NS_MODEL" > "$out/inputs.sha256"
bash neural_swept/run.sh --config planner_experiments/config/neural_minco.yaml --datasets "$out/datasets.yaml" --seeds 1 7 23 --methods geometric_selective neural_hybrid --output "$out/batch"
python3 planner_experiments/scripts/check_results.py "$out"/batch/*
python3 neural_swept/study.py "$out"
python3 neural_swept/playback.py "$out"
