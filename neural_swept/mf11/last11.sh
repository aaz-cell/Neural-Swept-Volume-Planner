#!/usr/bin/env bash
# Same CPU, same tasks and seed. Each component has independent file checkpoints.
set -euo pipefail
source neural_swept/mf11/env.sh
cpu=${MF11_CPU:-8}
stage() {
  name=$1
  shift
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
  taskset -c "$cpu" "$P" -u "$@" >> "$O/logs/$name.log" 2>&1
}
stage review_all "$F/check_review11.py" all
for split in original unseen ros2 sealed;do
  stage "clock_$split" "$F/clock11.py" "$split"
done
