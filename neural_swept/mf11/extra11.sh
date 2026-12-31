#!/usr/bin/env bash
set -euo pipefail
source neural_swept/mf11/env.sh
for study in full short; do
 cap=500
 if [[ "$study" == short ]];then cap=100;fi
 tag="raster_$study"
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "${MF11_CPU:-8}" "$P" -u "$F/raster11.py" "$tag" "$cap" turn raster port fine16 >> "$O/logs/$tag.log" 2>&1
done
for split in original unseen;do
 tag="memo_$split"
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "${MF11_CPU:-8}" "$P" -u "$F/quick11.py" "$tag" "$split" screen eager memo >> "$O/logs/$tag.log" 2>&1
done
for split in original unseen ros2;do
 tag="cert_$split"
 printf '%s %s\n' "$(date -u +%FT%TZ)" "$tag"
 taskset -c "${MF11_CPU:-8}" "$P" -u "$F/certified11.py" "$tag" "$split" dual_base dual_memo hull_memo triple_memo >> "$O/logs/$tag.log" 2>&1
done
taskset -c "${MF11_CPU:-8}" "$P" -u "$F/threshold11.py" threshold_full all >> "$O/logs/threshold_full.log" 2>&1
