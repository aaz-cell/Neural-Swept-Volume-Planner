#!/usr/bin/env bash
set -eo pipefail
F=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$F"/../../.. && pwd)
U=$ROOT/results/mf12/vendor/realtime
R=$ROOT/results/mf12/realtime
PIN=1e8e901c232b638723e464ee10733dcc5a27b278
mkdir -p "$R"/{logs,build,home}
if [ ! -d "$U/.git" ]; then
    git clone https://github.com/ZJU-FAST-Lab/Real-Time-SVSDF-Planner.git "$U"
    git -C "$U" checkout --detach "$PIN"
fi
test "$(git -C "$U" rev-parse HEAD)" = "$PIN"
test -z "$(git -C "$U" status --porcelain)"
export R ROOT F U PIN HOME=$R/home
