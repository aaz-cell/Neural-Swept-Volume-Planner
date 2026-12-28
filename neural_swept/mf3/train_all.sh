#!/bin/bash
set -eo pipefail
: "${P:?}" "${MF3_OUT:?}"
d=neural_swept/mf3
"$P" "$d/data3.py" data
for group in "E A B C D" "E_noG E_noO E_noT E_noC"; do
 pids=()
 for key in $group; do
  "$P" "$d/train.py" data "$key" "${EPOCHS:-45}" --resume >"$MF3_OUT/train_$key.log" 2>&1 &
  pids+=($!)
 done
 for pid in "${pids[@]}";do wait "$pid";done
done
