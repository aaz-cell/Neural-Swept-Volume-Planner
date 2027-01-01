#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../../.."
source neural_swept/mf12/replay/env.sh
taskset -c 6 "$MF12_REPLAY_PYTHON" -B neural_swept/mf12/implicit/check_curves.py | tee results/mf12/implicit/logs/curve_errors.log
