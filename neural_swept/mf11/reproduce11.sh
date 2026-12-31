#!/usr/bin/env bash
# Run from within any directory. New results and all builds go to one dedicated root.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-smoke}
case "$mode" in
  smoke|build|freeze|data|train|tests|pilots|formal|diagnose|report|math|late|api|full|references|capacity|subcover|jointcover|lasers|rooms|handoff|reserve|order|bins|complete) ;;
  *) echo "choices: build smoke freeze tests data train pilots formal diagnose report math late api full references capacity subcover jointcover lasers rooms handoff reserve order bins complete" >&2; exit 2;;
esac
export MF11_OUT=${MF11_OUT:-"$PWD/results/mf11-replica"}
# Neither a researcher accidentally exporting an old path nor a symlink should
# address old measurements. A new run needs a fresh folder or our own marker.
out_abs=$(realpath -m "$MF11_OUT")
for old in results/mf{1..11} models/mf{1..11} neural_swept docs;do
  orig=$(realpath -m "$old")
  [[ "$out_abs" != "$orig" && "$out_abs"/ != "$orig"/* ]] || { echo "Protected: $out_abs" >&2; exit 2; }
done
if [[ -d "$MF11_OUT" && ! -e "$MF11_OUT/.mf11" && -n "$(ls -A "$MF11_OUT")" ]];then
 echo "Existing output folder without MF11 replica marker, select another MF11_OUT." >&2
 exit 2
fi
mkdir -p "$MF11_OUT"
export MF11_CPU=${MF11_CPU:-8} MF11_INDEX="$MF11_OUT/mf10-index"
export MF11_MODEL="$MF11_OUT/models"
export WORKERS=${WORKERS:-6}
export P=${P:-python3}
unset PYTHONOPTIMIZE
export FULL_AUDIT=hull
stamp=$(sha256sum neural_swept/mf11/*.{cpp,hpp,py,sh,json}|sha256sum|cut -d' ' -f1)
if [[ -f "$MF11_OUT/.mf11" && $(cat "$MF11_OUT/.mf11") != "$stamp" ]];then
 echo "Code changed since this replica was made. Choose a fresh MF11_OUT." >&2; exit 2
fi
echo "$stamp" > "$MF11_OUT/.mf11"
source neural_swept/mf11/env.sh
mkdir -p "$O"/{done,models}
printf 'MF11_OUT=%s, mode=%s, CPU=%s\n' "$O" "$mode" "$MF11_CPU"
taskset -c "$MF11_CPU" "$P" -c 'import sys; assert __debug__;print(sys.version)'
# No writes to older experiments. Build the older native helpers in the replica.
export MF7_OUT="$O/compat/m7" MF7_MODEL="$PWD/models/mf7" MF5_OUT="$O/compat/m5" MF6_OUT="$O/compat/m6"
export MF2_BUILD="$O/compat/m2" MF3_OUT="$O/compat/m3" MF4_OUT="$O/compat/m4"
export MF10_MODEL="$PWD/models/mf10" MF9_MODEL="$PWD/models/mf9"
run_one() {
 local name=$1
 shift
 if [[ -e "$O/done/$name" ]]; then echo "resume $name";return;fi
 printf '%s %s ' "$(date -u +%FT%TZ)" "$name" | tee -a "$O/logs/commands.txt"
 printf '%q ' "$@" >>"$O/logs/commands.txt"
 printf '\n' >>"$O/logs/commands.txt"
 "$@" >> "$O/logs/$name.log" 2>&1 || { tail -n 18 "$O/logs/$name.log";return 1; }
 date -u +%FT%TZ > "$O/done/$name"
 echo ok
}
pinned(){ local job=$1;shift;run_one "$job" taskset -c "$MF11_CPU" "$P" -u "$@"; }
run_one source_preflight "$P" -I "$F/test_sources11.py"
make_inputs(){
 run_one restore "$P" "$F/restore11.py"
 mkdir -p "$MF3_OUT/data/E" "$MF7_OUT"
 cp neural_swept/mf3/model/{weights.txt,margin.txt} "$MF3_OUT/data/E/"
 cp results/mf7/{train,val,hard,ID}.csv "$MF7_OUT/"
 run_one m2 bash neural_swept/mf2/build.sh
 run_one m3 bash neural_swept/mf3/build.sh
 run_one contacts bash neural_swept/mf3/native.sh contacts
 for lib in core events search;do run_one "m4_$lib" bash neural_swept/mf4/build.sh "$lib";done
 for n in 5 6 7;do run_one "m$n" bash "neural_swept/mf$n/build.sh";done
 for lib in build build_mixed build_tiles build_steer build_portal build_lift build_raster build_quick build_review;do
  run_one "$lib" bash "$F/$lib.sh"
 done
}
archives(){
 # Verify cached MF10 archives in place read-only, or fetch a fresh local copy.
 if [[ "$MF10_DATA" == "$PWD/results/mf10/raw" && ! -f "$MF10_DATA/BARN_dataset.zip" ]];then export MF10_DATA="$O/archives";fi
 if [[ -e "$MF10_DATA/BARN_dataset.zip" && "$MF10_DATA" != "$O/archives" ]];then
   run_one public_source "$P" neural_swept/mf10/download10.py --offline
 else
   run_one public_source "$P" neural_swept/mf10/download10.py
 fi
}
set_cover(){
 run_one freeze "$P" -u "$F/protocol.py"
 pinned barn "$F/barn11.py"
 pinned nav "$F/feasibility11.py"
}
make_inputs
run_one environment "$P" "$F/environment11.py"
if [[ "$mode" == build ]]; then exit;fi
if [[ "$mode" == api ]];then source "$F/late11.sh";source "$F/floorwork11.sh";build_latest;build_room_kernels;exit;fi
archives
if [[ "$mode" == tests || "$mode" == full || "$mode" == complete || "$mode" == smoke ]]; then
 for test in test_solid test_solver test_planes test_mixed verified11 threshold11 review11 test_release11 bundle11 pose11 strip11;do pinned "$test" "$F/$test.py";done
 if [[ "$mode" == smoke ]];then
  pinned backends "$F/frozen_base.py" smoke_base
  pinned smoke "$F/smoke11.py"
  exit
 fi
 run_one pilot_data "$P" -u "$F/solid_data11.py" pilot:300
 for test in knot11 collector11 portal11 elastic11 lift11 atlas11 front11 tiles11 reach11 flow11 margin11 steer11 replay11 raster11 quick11 reduce11;do pinned "$test" "$F/$test.py";done
 if [[ "$mode" == tests ]];then exit;fi
fi
set_cover
if [[ "$mode" == freeze ]];then exit;fi
source "$F/phases11.sh"
