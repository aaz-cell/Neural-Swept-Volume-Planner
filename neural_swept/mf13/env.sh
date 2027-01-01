# Source from MF13 checkout only. Keep legacy outputs away from source assets.
export MF13_BASE="${MF13_BASE:-/home/zzz/neural_swept_ws}"
export MF11_OUT="$PWD/results/mf13/runtime" MF11_TUBE=axial FULL_AUDIT=hull
export MF11_MODEL="$MF13_BASE/models/mf11" MF11_INDEX="$MF13_BASE/results/mf10" MF10_DATA="$MF13_BASE/results/mf10/raw"
export MF11_REBUILD_INPUTS=0 PYTHONDONTWRITEBYTECODE=1
export P="${MF13_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}"
source neural_swept/mf11/env.sh
export PYTHONPATH="$PWD/neural_swept/mf13:$PYTHONPATH:$MF13_BASE/results/mf11/dependencies/py:$MF13_BASE/results/mf3/deps"
for src in "$MF13_BASE"/results/mf12/replay/{*.so,compat/*.so,compat/points.csv,frozen.csv,frozen.json,locked_inputs.json}; do
    dst="$MF11_OUT/${src#*/mf12/replay/}"
    if [[ ! -e "$dst" ]]; then cp -n -p "$src" "$dst" || return 1; fi
    cmp -s "$src" "$dst" || { echo "Frozen input mismatch: $src" >&2; return 1; }
done
export PYTHONPATH="$PWD/neural_swept/mf13:$MF13_BASE/neural_swept/mf11:$(printf "$MF13_BASE/neural_swept/mf%s:" {10..2})$MF13_BASE/neural_swept:$PYTHONPATH"
