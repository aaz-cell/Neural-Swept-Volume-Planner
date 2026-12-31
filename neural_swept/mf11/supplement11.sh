#!/usr/bin/env bash
# Single process at a time. Do not overlap with the main protocol runner.
set -euo pipefail
source neural_swept/mf11/env.sh
cpu=${MF11_CPU:-8}
run_pinned() {
 local name=$1
 shift
 local start=$SECONDS
 printf 'begin %s ' "$name"
 date -u '+%FT%TZ'
 printf '%q ' taskset -c "$cpu" "$P" -u "$@" >> "$O/logs/supplement.commands"
 printf '\n' >> "$O/logs/supplement.commands"
 taskset -c "$cpu" "$P" -u "$@" >> "$O/logs/$name.log" 2>&1
 echo "done $name $((SECONDS-start)) seconds"
}
run_pinned verify_lock "$F/trial11.py" lock
run_pinned dual_full "$F/ledger11.py" dual_full all
run_pinned limits_full "$F/flow11.py" dual_full
run_pinned quality "$F/synthetic11.py" quality quality 640 fast_elastic fast_polish fast_full fast_bandcoarse-2 fast_bandcoarse-1 fast_bandzero-1 fast_bandhand-1 fast_bandrand-1 fast_policy1-1101 fast_policy1-1102 fast_policy1-1103 B5
for split in holdout transfer challenge original;do
 run_pinned "risk_$split" "$F/cost_test11.py" "$split"
done
run_pinned flow_public "$F/routes.py" flow_public all 500 reserveflow reservecompactflow reserveshiftflow
run_pinned route_recovery "$F/portfolio11.py" route_recovery original adaptive
run_pinned route_confirm "$F/portfolio11.py" route_confirm confirm adaptive turn reserveshiftflow
run_pinned route_ros2 "$F/portfolio11.py" route_ros2 ros2 adaptive turn reserveshiftflow
run_pinned route_barnshape "$F/portfolio11.py" route_barnshape barnshape adaptive turn
