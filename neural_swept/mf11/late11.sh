# Sourced from reproduce11.sh. Budgeted fast-path studies and map-scale tests.
build_latest(){
 local b
 for b in dyadic angle outer door fused stripe bi overgrid cell traverse runs fringe shadow flat subcover; do
  run_one "build_$b" bash "$F/build_$b.sh"
 done
 export MF11_TUBE=axial
 pinned outlines "$F/test_outline11.py"
 pinned entry "$F/test_entry11.py"
 pinned entry_gate "$F/test_oneclock11.py"
 pinned buffer_api "$F/test_buffer11.py"
 pinned order_api "$F/test_local_cut11.py"
 pinned chord_check "$F/chord11.py" test
 pinned frame_tests "$F/test_frame11.py"
 pinned example "$F/example11.py"
}
stage_measure(){
 [[ -f "$O/dual_full.csv" && -f "$O/boundwindow_ros2.csv" && -f "$O/boundwindow_original.csv" ]] || {
   echo 'Run full through the arithmetic measurements before requesting late.' >&2
   return 1
 }
 build_latest
 pinned headroom "$F/headroom11.py"
 pinned fused "$F/fused11.py" test regression dev
 pinned common "$F/common11.py" dev original sealed unseen ros2 city
 pinned headroom_full "$F/headroom11.py" full
 pinned stripe "$F/stripe11.py" test dev ros2
 pinned bi "$F/bi11.py" test check dev ros2
 pinned overgrid "$F/overgrid11.py" test 1:64 2:128 4:256
 pinned cell "$F/cell11.py" test fine ros2 fine:diag ros2:diag
 pinned traverse "$F/traverse11.py" test ros2
 pinned runs "$F/runs11.py" test same fine ros2
 pinned fringe "$F/fringe11.py" test 4:256 8:512
 pinned range "$F/range11.py" fine ros2
 pinned shadow "$F/shadow11.py" test fine ros2
 pinned flat "$F/flat11.py" test fine ros2:diag ros2
 pinned transfer "$F/transfer11.py" freeze window route
 certify_file_groups axial \
  'original common_original' \
  'ros2 common_ros2 stripe_ros2 bi_ros2 cell_ros2 cell_diag_ros2 traverse_ros2 runs_ros2 range_ros2 range_diag_ros2 shadow_ros2 flat_ros2 flat_diag_ros2' \
  'fine cell_fine cell_diag_fine runs_fine range_fine range_diag_fine shadow_fine flat_fine' \
  'dev batch_dev stripe_dev bi_dev common_dev' 'city common_city' \
  'rosplus transfer_window transfer_route' 'unseen common_unseen' 'sealed common_sealed'
 pinned late_envelopes "$F/dyadic11.py" summary
 pinned scan_book "$F/scan_book11.py"
}
stage_veto(){
 pinned raster_yaw "$F/raster11.py" raster_yaw 500 port fine16 fine24
 pinned predicate "$F/predicate11.py" test dev checked
 pinned veto "$F/veto11.py" dev regression original sealed unseen ros2 city
 pinned nest "$F/nest11.py" test dev
 pinned together "$F/together11.py" test regression dev original sealed unseen ros2 city
 pinned oneclock "$F/oneclock11.py" dev original sealed city ros2 rosplus
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned maps2_final "$F/maps2.py" window route report
 pinned opportunity "$F/bounds_last11.py" cover maps2 decompose
 # Unscored diagnostics. Scope follows the just-written classifications.
 pinned post_maps2 "$F/retrospect11.py" replay refine
 pinned post_span "$F/span11.py"
 pinned post_time "$F/time_replay11.py" negative positive
 run_one build_bend bash "$F/build_bend.sh"
 pinned post_bend "$F/bend11.py" test diagnose
 pinned post_elbow "$F/elbow11.py"
 pinned post_book "$F/post_book11.py"
 pinned junction_test "$F/test_junction11.py"
 pinned junction_inputs "$F/junction11.py" freeze
 pinned junction "$F/junction11.py" run report
 pinned junction_post "$F/junction_capacity11.py" run report
 pinned boxes_check "$F/test_sweepbox11.py" test dev junction
 pinned turn_boxes "$F/boxtrial11.py" run report
 pinned turn_transfer "$F/transferturn11.py" freeze run report
 pinned uniform "$F/uniform11.py" run report
 pinned uniform_broadphase "$F/boxtiming11.py" run report
 pinned hull_stalls "$F/stall11.py" measured
 pinned hull_construction "$F/chord11.py" run report
 pinned resource_check "$F/resource11.py" check
 pinned point9_inputs "$F/historical_points11.py" freeze
 pinned point9_work "$F/historical_points11.py" run report
 pinned resource_controls "$F/resource11.py" full report
 certify_file_groups axial \
  'original uniform_original uniform_boxes uniform_chords resource_k4 resource_k8 resource_k16 resource_q300 resource_q1000 resource_timed' \
  'maps2 maps2_window maps2_route' \
  'junction junction_window junction_capacity junction_boxes' \
  'junction3 junction_fresh' \
  'dev clock_dev joint_dev allroute_dev cert_dev dual_pilot parity_dev' \
  'ros2 raster_dev raster_yaw raster_full raster_short' \
  'dev veto_dev together_dev oneclock_dev' \
  'original veto_original together_original oneclock_original' \
  'sealed veto_sealed together_sealed oneclock_sealed' \
  'ros2 veto_ros2 together_ros2 oneclock_ros2' \
  'city veto_city together_city oneclock_city' \
  'unseen veto_unseen together_unseen' \
  'rosplus oneclock_rosplus'
 pinned final_audit "$F/dyadic11.py" summary
}
stage_portable(){
 local group=$1
 pinned "claim_$group" "$F/capsule11.py" "$group"
 run_one "rational_$group" "$P" -u -I "$F/verify_capsule11.py" "$O/portable/capsule_$group.json.gz" --raw "$MF10_DATA" --out "$O/portable/$group" --workers "$WORKERS"
}
stage_independent(){
 local shared=(--root "$O" --raw "$MF10_DATA" --table "$MF11_INDEX/points.csv")
 pinned initial_export "$F/startpack11.py"
 run_one initial_pilot "$P" -u -I "$F/start11.py" "${shared[@]}" --workers "$WORKERS" --pilot
 run_one initial_check "$P" -u -I "$F/start11.py" "${shared[@]}" --workers "$WORKERS"
 run_one full_scopes "$P" -u -I "$F/scope11.py" "${shared[@]}"
 run_one full_components "$P" -u -I "$F/cutset11.py" "${shared[@]}"
 run_one full_duration "$P" -u -I "$F/portcheck11.py" "${shared[@]}"
 run_one full_export "$P" -u -I "$F/wholecase11.py" pack --root "$O"
 run_one route_pilot "$P" -u -I "$F/wholecase11.py" pilot "${shared[@]}" --workers "$WORKERS"
 run_one route_proof "$P" -u -I "$F/wholecase11.py" verify "${shared[@]}" --workers "$WORKERS"
 run_one evidence "$P" -u -I "$F/evidence11.py" join --root "$O"
 pinned initial_effect "$F/gain11.py"
 run_one time_grid "$P" -u -I "$F/temporal11.py" "${shared[@]}" --workers "$WORKERS"
 pinned time_cloud "$F/timecloud11.py"
 run_one alias_edge "$P" -u -I "$F/alias11.py" "${shared[@]}"
 run_one after_export "$P" -u "$F/afterpack11.py"
 run_one after_pilot "$P" -u -I "$F/after11.py" "${shared[@]}" --workers "$WORKERS" --pilot
 run_one after_check "$P" -u -I "$F/after11.py" "${shared[@]}" --workers "$WORKERS"
 run_one severity_pilot "$P" -u -I "$F/depthband11.py" "${shared[@]}" --workers "$WORKERS" --pilot
 run_one severity "$P" -u -I "$F/depthband11.py" "${shared[@]}" --workers "$WORKERS"
 run_one component_pilot "$P" -u -I "$F/depthband11.py" "${shared[@]}" --workers "$WORKERS" --components --pilot
 run_one component_check "$P" -u -I "$F/depthband11.py" "${shared[@]}" --workers "$WORKERS" --components
 run_one cross_receipts "$P" -u -I "$F/bridge_history11.py" --root "$O"
 run_one post_summary "$P" -u "$F/after_table11.py"
}
stage_latest(){
 stage_measure
 stage_veto
 pinned isometry "$F/isometry11.py" native map canonical
 pinned late_report "$F/late_report11.py"
 pinned cluster_tests "$F/inference11.py"
 pinned frontier_figures "$F/frontier11.py"
 pinned publication "$F/publication11.py"
 pinned verify_book "$F/verify_book11.py"
 pinned targets "$F/targets11.py"
 stage_portable pilot
 stage_portable primary
}
# Isolated study. A compiler, upstream archive and libconsole_bridge are
# required only for this branch. The full workflow does not download STOMP.
stage_references(){
 run_one build_reference bash "$F/build_reference.sh"
 # junction11 imports bend11 when freezing the new query sets.
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 pinned uniform_broadphase "$F/boxtiming11.py" run report
 pinned hull_stalls "$F/stall11.py" measured
 pinned hull_construction "$F/chord11.py" run report
 pinned reference_test "$F/reference11.py" test
 pinned reference_dev "$F/reference11.py" dev
 pinned provider_checks "$F/controlled11.py" test
 pinned reference_original "$F/reftrial11.py" original
 pinned reference_even4 "$F/reftrial11.py" even4
 pinned controlled "$F/controlled11.py" dev even4 original
 certify_file_groups axial \
  'original uniform_boxes uniform_chords reference_original controlled_original' \
  'dev reference_dev controlled_dev' \
  'even4 reference_even4 controlled_even4'
 pinned supplemental_audit "$F/dyadic11.py" summary
 pinned reference_report "$F/reference_report11.py"
 if [[ -f "$O/done/verify_book" ]];then
  pinned extended_book "$F/verify_book11.py"
  pinned extended_targets "$F/targets11.py"
 fi
}
stage_capacity(){
 pinned watchdog "$F/capacity11.py" test
 pinned capacity "$F/capacity11.py" original even4
 certify_file_groups axial 'original capacity_original' 'even4 capacity_even4'
 pinned capability_audit "$F/dyadic11.py" summary
 pinned portability_pilot "$F/rescale11.py" pilot
 pinned portability_full "$F/rescale11.py" all
 pinned recess_negative "$F/corner_proof11.py" --map "${MF11_MAPS2:-$O/raw/maps2}/mapf-map.zip"
 pinned recess_continuous "$F/notch_cert11.py" --map "${MF11_MAPS2:-$O/raw/maps2}/mapf-map.zip"
 pinned expense_check "$F/adviser11.py" test
 pinned expense_oracle "$F/adviser11.py" report
 pinned transport_lock "$F/transport11.py" freeze
 pinned transport_report "$F/transport11.py" rescore
 pinned restricted_lock "$F/transport11.py" --common freeze
 pinned restricted_report "$F/transport11.py" --common rescore
 if [[ -f "$O/done/verify_book" ]];then
  pinned all_book "$F/verify_book11.py"
  pinned all_targets "$F/targets11.py"
 fi
}
# Optional experiment 11.108: a stronger sufficient test in optimization only.
stage_subcover(){
 run_one build_bend bash "$F/build_bend.sh"
 run_one build_subcover bash "$F/build_subcover.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 pinned subcover_pairs "$F/subcover11.py" test regression
 pinned subcover_pilot "$F/subcover11.py" dev
 pinned subcover_sets "$F/subcover_trial11.py" dev original even4
 certify_file_groups axial 'dev subcover_dev' 'original subcover_original' 'even4 subcover_even4'
 pinned filter_summary "$F/dyadic11.py" summary
 if [[ -f "$O/done/verify_book" ]];then
  pinned screened_book "$F/verify_book11.py"
  pinned screened_targets "$F/targets11.py"
 fi
}
stage_jointcover(){
 run_one build_reference bash "$F/build_reference.sh"
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 pinned combined_test "$F/test_jointcover11.py" test
 pinned combined_dev "$F/joint_trial11.py" dev
 pinned combined_trials "$F/joint_trial11.py" original even4 ros2
 certify_file_groups axial 'dev jointcover_dev' 'original jointcover_original' 'even4 jointcover_even4' 'ros2 jointcover_ros2'
 pinned combined_summary "$F/dyadic11.py" summary
 if [[ -f "$O/done/verify_book" ]];then
  pinned combined_book "$F/verify_book11.py"
  pinned combined_targets "$F/targets11.py"
  stage_portable full
  stage_independent
  run_one barn_interior "$P" -u "$F/interior11.py" test smoke full
  pinned barn_controls "$F/primitive11.py" smoke full
  for k in strand tether;do run_one "build_$k" bash "$F/build_$k.sh";done
  pinned barn_alternate "$F/square11.py" test run
 fi
}
stage_handoff(){
 # Same first-state and wall clock for return-to-input and C6 continuation.
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 pinned handoff_pilot "$F/referral11.py" test dev
 pinned handoff_confirm "$F/referral11.py" original even4
 certify_file_groups axial 'dev referral_dev' 'original referral_original' 'even4 referral_even4'
 pinned handoff_archive "$F/dyadic11.py" summary
 if [[ -f "$O/done/verify_book" ]];then
  pinned handoff_ledger "$F/verify_book11.py"
  pinned handoff_targets "$F/targets11.py"
 fi
}
# Same 90 mm gate. The extra margin analysis is strictly posterior.
stage_reserve(){
 run_one build_reference bash "$F/build_reference.sh"
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 run_one fifth_inputs "$P" -u "$F/even5.py"
 pinned reserve_equations "$F/reserve_qp11.py" test
 pinned reserve_small "$F/reserve_qp11.py" dev
 certify_file_groups axial 'dev reserve_dev'
 run_one reserve_small_review "$P" -u "$F/reserve_check11.py" dev
 pinned reserve_small_tables "$F/reserve_report11.py" reserve_dev
 pinned reserve_range_guard "$F/test_guard11.py"
 pinned reserve_compare "$F/reserve_qp11.py" original even5
 certify_file_groups axial 'original reserve_original' 'even5 reserve_even5'
 run_one reserve_bounds "$P" -u "$F/reserve_check11.py" original even5
 pinned reserve_tables "$F/reserve_report11.py" reserve_original reserve_even5
 pinned reserve_cause "$F/reserve_cause11.py" dev original even5
 pinned reserve_replay "$F/dyadic11.py" summary
 pinned margin_figure "$F/tradeoff11.py" extra
 if [[ -f "$O/done/verify_book" ]];then
  pinned reserve_book "$F/verify_book11.py"
  pinned reserve_targets "$F/targets11.py"
 fi
}
stage_reserve_history(){
 local shared=(--root "$O" --raw "$MF10_DATA" --workers "$WORKERS")
 run_one historical_reserve_dev "$P" -u -I "$F/reserve11.py" pilot "${shared[@]}"
 run_one historical_reserve_full "$P" -u -I "$F/reserve11.py" full "${shared[@]}"
 pinned historical_reserve_table "$F/reserve_report11.py" jointcover_original
}
