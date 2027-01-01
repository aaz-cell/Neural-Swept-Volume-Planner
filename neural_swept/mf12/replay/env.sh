# Source from repository root. Keep all legacy imports, builds and plots off MF1–11.
export PYTHONDONTWRITEBYTECODE=1 MF11_TUBE=axial FULL_AUDIT=hull
export MF11_OUT="$PWD/results/mf12/replay" MF11_MODEL="$PWD/models/mf11"
export MF11_INDEX="$PWD/results/mf10" MF10_DATA="$PWD/results/mf10/raw"
export MF11_REBUILD_INPUTS=0
export MF12_REPLAY_PYTHON="${MF12_REPLAY_PYTHON:-$HOME/anaconda3/envs/lingbot-map/bin/python}"
_replay12_init() {
    local F O P="$MF12_REPLAY_PYTHON" src dst
    test -f neural_swept/mf11/env.sh || return 1
    source neural_swept/mf11/env.sh || return 1
    export PYTHONPATH="$PWD/neural_swept/mf12/replay:$PYTHONPATH:$PWD/results/mf11/dependencies/py"
    for src in results/mf11/{*.so,compat/*.so,compat/points.csv,frozen.csv,frozen.json,locked_inputs.json}; do
        dst="$MF11_OUT/${src#results/mf11/}"
        if [[ ! -f "$dst" ]]; then
            cp -p -- "$src" "$dst" || return 1
        fi
        cmp -s "$src" "$dst" || { echo "Frozen input mismatch: $src" >&2; return 1; }
    done
}
_replay12_init || return 1
unset -f _replay12_init
