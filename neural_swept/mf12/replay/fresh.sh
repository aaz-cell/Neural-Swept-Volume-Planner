#!/usr/bin/env bash
# Run from repository root. Raw benchmark files must stay local.
set -euo pipefail
dir=neural_swept/mf12/replay
source "$dir/env.sh"
src=https://www.movingai.com/benchmarks/wc3maps512
dest="$MF11_OUT/fresh/raw"
mkdir -p "$dest" "$MF11_OUT/logs" "$MF11_OUT/fresh/wc3"
for suffix in map scen; do
    file="wc3maps512-$suffix.zip"
    if [[ ! -f "$dest/$file" ]]; then
        curl --fail --location --retry 2 "$src/$file" -o "$dest/$file.partial"
        mv "$dest/$file.partial" "$dest/$file"
    fi
done
taskset -c 8 "$MF12_REPLAY_PYTHON" -u "$dir/dedup12.py" 2>&1 | tee -a "$MF11_OUT/logs/dedup12.log"
taskset -c 8 "$MF12_REPLAY_PYTHON" -u "$dir/prepare_fresh12.py" 2>&1 | tee -a "$MF11_OUT/logs/prepare_wc3.log"
