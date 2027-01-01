#!/usr/bin/env bash
# Run from repository root. No builds. Only copies frozen binary inputs.
set -euo pipefail
dir=neural_swept/mf12/replay
source "$dir/env.sh"
cohort="${1:-original}"
[[ "$cohort" == original || "$cohort" == dev ]] || exit 2
one_core() {
    taskset -c 8 "$MF12_REPLAY_PYTHON" -u "$@"
}
logs="$MF11_OUT/logs"
one_core "$dir/test_replay12.py" 2>&1 | tee -a "$logs/test_replay12.log"
for solver in gate_joint base_joint bucket; do
    label="${solver}_${cohort}"
    if [[ "$solver" == bucket ]]; then
        one_core "$dir/route_replay12.py" "$cohort" 2>&1 | tee -a "$logs/$label.log"
    else
        one_core "$dir/run_replay12.py" "$cohort" --solver "$solver" 2>&1 | tee -a "$logs/$label.log"
    fi
    one_core "$dir/summarize12.py" "$cohort" --solver "$solver" 2>&1 | tee -a "$logs/audit_$label.log"
    one_core neural_swept/mf11/dyadic11.py "$cohort" "$label" 2>&1 | tee -a "$logs/axial_$label.log"
done
one_core neural_swept/mf11/dyadic11.py summary 2>&1 | tee -a "$logs/axial_$cohort.log"
if [[ "$cohort" == original ]]; then
    one_core "$dir/paired_gain12.py" 2>&1 | tee -a "$logs/effects.log"
    one_core "$dir/cases12.py" 2>&1 | tee -a "$logs/cases.log"
fi
