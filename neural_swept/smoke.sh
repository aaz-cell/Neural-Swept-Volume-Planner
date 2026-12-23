#!/bin/bash
# 先按文档编译 catkin。每次在全新目录完成 CPU 闭环。
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
out=$(mktemp -d "$PWD/results/smoke-XXXXXXXX")
echo "$out"
exec > >(tee "$out/closed_loop.log") 2>&1
py=${TORCH_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}
export NS_CONFIG="$out/selective.yaml"
cp isweep_planner/config/neural_swept.yaml "$NS_CONFIG"
bash neural_swept/build.sh
python3 neural_swept/scenes.py "$out/maps"
batch() {
  local task=$1 name=$2
  shift 2
  bash neural_swept/run.sh --config planner_experiments/config/neural_swept.yaml \
    --tasks "$task" --output "$out/$name" "$@"
}
batch "$out/maps/collect/tasks.yaml" collect --methods geometric_selective
batch planner_experiments/tasks/bench_random_obstacles_seed1.yaml original --task-ids task_001 --methods geometric_selective
# 原地图的轨迹在 T 形车体下重新计算监督，绝不复用矩形距离。
cat "$out"/{collect,original}/*/runs/*/swept.trace > "$out/source.trace"
python3 neural_swept/data.py "$out/model" --trace "$out/source.trace" --config "${TRAIN_CONFIG:-neural_swept/smoke.yaml}"
"$py" neural_swept/train.py "$out/model" --device "${DEVICE:-cpu}"
python3 neural_swept/check.py "$out/model"
export NS_MODEL="$out/model/model.txt"
batch "$out/maps/test/tasks.yaml" compare
python3 planner_experiments/scripts/check_results.py "$out"/compare/*
python3 neural_swept/report.py "$out"/compare/* "$out/model" "$out/report"
batch "$out/maps/channel/tasks.yaml" channel --methods neural_hybrid
batch "$out/maps/blocked/tasks.yaml" blocked --methods neural_hybrid
NS_MODEL="$out/no-model" batch "$out/maps/test/tasks.yaml" missing --methods neural_selective
# 人为放宽初值时间设计，制造动力学 gate 拒绝，验证严格后端接管。独立于五方法对比。
sed 's/^acceleration: .*/acceleration: 8.0/' "$NS_CONFIG" > "$out/fault.yaml"
NS_CONFIG="$out/fault.yaml" batch "$out/maps/test/tasks.yaml" fault --methods neural_hybrid
python3 neural_swept/danger.py "$out"
(cd "$out" && sha256sum model/model.txt model/config.yaml model/data.npz source.trace selective.yaml fault.yaml > inputs.sha256)
python3 neural_swept/accept.py "$out"
echo "Results $out"
