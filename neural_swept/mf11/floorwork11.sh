# Public floor plans and the clipped rotation template. Sourced at repo root.
build_room_kernels(){
 local k
 for k in pages bands_route cornerlinks phase rowrequest ring shell;do
   run_one "build_$k" bash "$F/build_$k.sh"
 done
 pinned rooms_api "$F/test_rooms11.py"
}
stage_stencil(){
 build_room_kernels
 run_one build_stencil_cost bash "$F/build_stencil_cost.sh"
 pinned stencil_profile "$F/stencil_cost11.py"
 pinned rowrequest "$F/rowrequest11.py" small dev
 pinned active_test "$F/activegraph11.py" test
}
stage_subtract(){
 # Deliberately retain and diagnose the extra resource-limit outcomes.
 pinned ring "$F/ring11.py" test small dev
 pinned shell "$F/shell11.py" small dev limit
}
stage_graph(){
 local family=$1
 shift
 local setname
 for setname in "$@";do
   pinned "${family}_${setname}" "$F/${family}11.py" "$setname"
   certify_file_groups axial "$setname ${family}_${setname}_route"
 done
}
stage_rooms(){
 local k
 run_one build_reference bash "$F/build_reference.sh"
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 stage_stencil
 prepare_ipa
 pinned ipa_count "$F/ipa_stats11.py" count
 for k in window route;do
   pinned "ipa_$k" "$F/ipa11.py" "$k"
   certify_file_groups axial "ipa ipa_$k"
   pinned "ipa_stats_$k" "$F/ipa_stats11.py" "$k"
 done
 run_one ipa_outer "$P" -u "$F/ipa_bounds11.py" test 0 book0 1 book1
 for k in strand tether;do run_one "build_$k" bash "$F/build_$k.sh";done
 run_one ipa_posterior "$P" -u "$F/indoorproof11.py" test 0 1 book
 run_one ipa_axis "$P" -u "$F/orient11.py" test run
 run_one build_streamcut bash "$F/build_streamcut.sh"
 run_one ipa_stream "$P" -u "$F/streamcut11.py" test 0 1
 run_one ipa_stream_fine "$P" -u "$F/lastcut11.py" test run
 stage_subtract
 stage_graph shellgraph ipa
 run_one ipa_facts "$P" -u "$F/roomfacts11.py"
 run_one ipa_detour "$P" -u "$F/clearpath11.py" test run
 run_one ipa_consolidated "$P" -u "$F/roomfacts11.py" extended
 pinned room_plots "$F/indoor_plot11.py" rooms
 pinned rooms_final "$F/dyadic11.py" summary
 if [[ -f "$O/done/verify_book" ]];then
   pinned rooms_extended_book "$F/verify_book11.py"
   pinned rooms_extended_targets "$F/targets11.py"
 fi
}

prepare_ipa(){
 export MF11_IPA="${MF11_IPA:-$O/raw/ipa-986c1838.tar.gz}"
 if [[ ! -f "$MF11_IPA" ]];then
   if [[ "$MF11_IPA" != "$O/raw/ipa-986c1838.tar.gz" ]];then
     echo "Missing specified MF11_IPA file" >&2;return 1
   fi
   mkdir -p "$O/raw"
   run_one ipa_source curl -fLsS --retry 2 --connect-timeout 10 --max-time 240 \
    'https://codeload.github.com/ipa320/ipa_coverage_planning/tar.gz/986c18384ed884dadd3bc857cd0c47c13b7d4716' \
    --output "$MF11_IPA.part"
   mv "$MF11_IPA.part" "$MF11_IPA"
 fi
 # Strict SHA-256 is checked on every read, and no archive path is extracted.
 run_one ipa_inputs "$P" -u "$F/ipa11.py" freeze test
}
stage_order(){
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 prepare_bonn
 run_one laser_new_queries "$P" -u "$F/laserhold11.py" freeze test
 prepare_ipa
 pinned order_test "$F/ordering11.py" test fine stress
 pinned preview_test "$F/subset_screen11.py" test fine stress
 certify_file_groups axial 'fine ordering_fine order2_fine' 'stress ordering_stress order2_stress'
 local name
 for name in ros2 bonn laserhold ipa;do
  pinned "preview_$name" "$F/subset_screen11.py" "$name"
  certify_file_groups axial "$name order2_$name"
 done
 pinned preview_audits "$F/dyadic11.py" summary
 pinned preview_strata "$F/order_report11.py" test historical
 pinned order_figure "$F/tradeoff11.py" order
 if [[ -f "$O/done/verify_book" ]];then
  pinned preview_book "$F/verify_book11.py"
  pinned preview_targets "$F/targets11.py"
 fi
}
stage_bins(){
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 prepare_ipa
 run_one bins_inputs "$P" -u "$F/bins11.py" freeze test
 pinned bins_window "$F/bins11.py" run
 certify_file_groups axial 'bins bins_window'
 pinned bins_strata "$F/order_report11.py" test bins
 pinned bins_archive "$F/dyadic11.py" summary
 if [[ -f "$O/done/preview_strata" ]];then
  pinned split_figure "$F/order_plot11.py"
 fi
 if [[ -f "$O/done/verify_book" ]];then
   pinned bins_book "$F/verify_book11.py"
   pinned bins_targets "$F/targets11.py"
 fi
}
