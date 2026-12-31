#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
cpu=${MF11_CPU:-8}
for split in original unseen;do
 printf '%s joint_%s\n' "$(date -u +%FT%TZ)" "$split"
 taskset -c "$cpu" "$P" -u "$F/bracket11.py" "$split" >> "$O/logs/joint_$split.log" 2>&1
done
for split in original unseen;do
 printf '%s cross_%s\n' "$(date -u +%FT%TZ)" "$split"
 taskset -c "$cpu" "$P" -u "$F/cross11.py" "$split" >> "$O/logs/cross_$split.log" 2>&1
done
for split in original unseen;do
 tag=margin_${split}
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "$cpu" "$P" -u "$F/margin11.py" "$tag" "$split" 8 fixed walls fixed94 pair >> "$O/logs/$tag.log" 2>&1
done
taskset -c "$cpu" "$P" -u "$F/margin11.py" margin16 original 16 fixed walls >> "$O/logs/margin16.log" 2>&1
for split in original unseen;do
 tag=local_${split}
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "$cpu" "$P" -u "$F/local11.py" "$tag" "$split" walls phase screen >> "$O/logs/$tag.log" 2>&1
done
for split in test public;do
 tag=late_${split}
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "$cpu" "$P" -u "$F/terminal_test11.py" "$split" >> "$O/logs/$tag.log" 2>&1
done
