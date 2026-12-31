# Sourced after the native checks. Each step and its internal shards resume independently.
stage_data() {
 local navinputs=(--raw "$MF10_DATA" --table "$MF11_INDEX/points.csv")
 pinned nav_winding "$F/rings_search11.py" "${navinputs[@]}" --bind
 pinned nav_replay -I "$F/barrier11.py" "${navinputs[@]}"
 pinned nav_plot "$F/barrier_plot11.py" "${navinputs[@]}"
 run_one source_ros "$P" -u "$F/slam_source11.py"
 run_one prepare_ros "$P" -u "$F/slam11.py"
 run_one confirm "$P" -u "$F/confirm11.py" confirm scale barnshape
 run_one procedural "$P" -u "$F/solid_data11.py" pilot:300 oracle:900 train:4800 val:1800 holdout:2400 transfer:1200
 run_one sealed_tasks "$P" -u "$F/sealed11.py" freeze
 run_one new_map_lock "$P" -u "$F/bracket11.py" freeze
 run_one new_decision_inputs "$P" -u "$F/terminal_data11.py" train validation test public
}
stage_train() {
 pinned baseline "$F/frozen_base.py" baseline
 pinned early "$F/early11.py"
 pinned initial_failures "$F/diagnose11.py" cut
 pinned active "$F/watch11.py" point solid
 pinned cost_oracle "$F/cost_oracle11.py"
 pinned rescue_oracle "$F/rescue_oracle11.py" oracle
 run_one learn_band "$P" -u "$F/train11.py"
 run_one rejection_labels "$P" -u "$F/decision11.py" train val
 run_one learn_stop "$P" -u "$F/fit_cost11.py"
 run_one late_labels "$P" -u "$F/terminal11.py" train validation
 run_one learn_restart "$P" -u "$F/terminal_fit11.py"
 run_one population_lock "$P" -u "$F/trial11.py" lock
 run_one risk_lock "$P" -u "$F/challenge11.py"
 run_one restart_lock "$P" -u "$F/terminal_data11.py" freeze
}
stage_pilots() {
 # Exploratory experiments, not counted as independent tests.
 pinned dev_routes "$F/routes.py" route_dev dev 500 locked patch expand
 pinned dev_front "$F/routes.py" front_dev dev 500 halt still lattice fine
 pinned dev_cascade "$F/routes.py" cascade_dev dev 500 turn biased cascade
 pinned dev_phase "$F/routes.py" phase_dev dev 500 shift shift16 twist
 pinned dev_shortcut "$F/routes.py" shortcut_dev dev 500 densepath prefixpath shortcut
 pinned dev_flow "$F/routes.py" flow_dev dev 500 flow compactflow shiftflow
 pinned dev_guard "$F/routes.py" guard_dev dev 500 reserveflow reservecompactflow reserveshiftflow
 pinned dev_portfolio "$F/portfolio11.py" portfolio_dev dev adaptive reverse smooth
 pinned pilot_recovery "$F/portfolio11.py" pilot
 pinned pilot_risk "$F/cost_test11.py" pilot
 pinned pilot_late "$F/terminal_test11.py" pilot
 pinned dual_pilot "$F/ledger11.py" dual_pilot dev
 pinned joint_dev "$F/bracket11.py" dev
 pinned cross_dev "$F/cross11.py" dev
 pinned margin_dev "$F/margin11.py" margin_dev dev 8 fixed combined fixed94 pair walls
 pinned lift_dev "$F/lift11.py" lift_dev dev walls axis eight together phase
 pinned portal_dev "$F/local11.py" portal_dev dev walls phase censor screen
 pinned memo_dev "$F/quick11.py" memo_dev dev screen eager memo
 pinned cert_dev "$F/certified11.py" cert_dev dev dual_base dual_memo hull_memo triple_memo
 pinned raster_dev "$F/raster11.py" raster_dev 500 raster lazy port adaptive
}
stage_formal() {
 pinned pilot "$F/lab11.py" lab_pilot pilot 300 fast_bandcoarse-2 fast_base fast_bridge fast_face fast_insert
 pinned leaf "$F/lab11.py" lab_collect pilot 300 leaf_guard leaf_min leaf_multi leaf_near leaf_precise
 pinned lab "$F/lab11.py" lab_oracle oracle 900 fast_bandcoarse-2 fast_base fast_bridge fast_insert fast_policy1-1101 leaf_multi leaf_near
 pinned paired_routes "$F/lab_routes11.py"
 pinned profile "$F/profile11.py"
 pinned cache_route "$F/routes.py" route_original all 500 locked expand
 pinned studies "$F/study11.py" regression eval_test eval_independent eval_shapes extra_original route_front eval_confirm extra_confirm eval_barnshape extra_barnshape eval_scale extra_scale eval_ros2 extra_ros2 budget_points budget_grid
 run_one supplement bash "$F/supplement11.sh"
 run_one close bash "$F/close11.sh"
 run_one extra bash "$F/extra11.sh"
 pinned sealed_window "$F/sealed11.py" window replay_window
 pinned sealed_route "$F/sealed11.py" route replay_route
 pinned review_dev "$F/check_review11.py" dev
 pinned clock_dev "$F/clock11.py" dev
 run_one allgates bash "$F/last11.sh"
 pinned parity_dev "$F/parity11.py" dev
 pinned parity "$F/parity11.py" original sealed
 pinned route_clock_dev "$F/route_clock11.py" dev
 pinned route_clock "$F/route_clock11.py" original sealed
 pinned estimate "$F/oracles11.py" bands fast_oracle masks lab_oracle
}
stage_diagnose() {
 pinned portal11 "$F/portal11.py"
 pinned door "$F/portal_negative11.py"
 pinned atlas24 "$F/atlas11.py" 24 128
 pinned atlas48 "$F/atlas11.py" 48 256 U long
 pinned atlas96 "$F/atlas11.py" 96 512 U long
 for dims in '2 8' '4 16' '8 32';do
   read -r f k <<< "$dims"
   pinned "steer_$f" "$F/steer11.py" "$f" "$k" 500
 done
 pinned tile4 "$F/tiles11.py" 4 16 500 all
 pinned tile8 "$F/tiles11.py" 8 32 500 random512-40
 pinned cylinders "$F/reach11.py" original 16 128
 for dims in '8 64' '16 128' '32 256';do
   read -r f k <<< "$dims"
   pinned "barn_shape_$f" "$F/reach11.py" shape "$f" "$k"
 done
 for wall in open wall refine;do
   run_one "outer_$wall" env MF11_OUTER="$wall" "$P" -u "$F/outer11.py"
 done
 pinned replay "$F/replay11.py" original unseen
 pinned bracket_check "$F/bracket_audit11.py"
 run_one residual "$P" -u "$F/residual11.py"
 pinned time_bound "$F/turn_bound11.py" memo_original 24 128
 pinned time_dev "$F/turn_trial11.py"
 pinned time_local24 "$F/turn_bound11.py" local_original 24 128
 pinned time_local48 "$F/turn_bound11.py" local_original 48 256
 pinned fixed_grid "$F/within11.py"
 pinned loose_relax "$F/kin_bound11.py" 24 128 0
 pinned minimum24 "$F/kin_bound11.py" 24 128
 pinned minimum48 "$F/kin_bound11.py" 48 256
 # The later MAPF diagnostic uses span11.py and maps2_late/report.csv.
 pinned span "$F/span_original11.py"
 pinned ramp "$F/ramp11.py" --study
 pinned overlap "$F/overlap11.py" --study
 pinned centre48 "$F/center11.py" 48 256 12
 pinned centre96 "$F/center11.py" 96 512 12
 pinned fiber48 "$F/fiber11.py" 48 256 12
 pinned fiber96 "$F/fiber11.py" 96 512 16
 pinned gates "$F/corridor11.py" 48 256 16
 pinned spline110 "$F/spline11.py" 110 40 4
 pinned spline180 "$F/spline11.py" 180 70 2
 pinned spline240 "$F/spline11.py" 240 160 2
 pinned cord "$F/cord11.py" trace 180 140
 pinned cord_hybrid "$F/cord11.py" hybrid 220 150
 pinned verdict "$F/verdict11.py"
 pinned holdout_bound "$F/holdout_bound11.py" unseen sealed report
}
stage_report() {
 run_one stats "$P" -u "$F/report11.py"
 pinned cases "$F/cases11.py"
 pinned draw "$F/draw11.py"
 pinned figures "$F/figures11.py"
}
source "$F/math11.sh"
source "$F/late11.sh"
source "$F/laserwork11.sh"
source "$F/floorwork11.sh"
case "$mode" in
 data) stage_data;;
 train) stage_data;stage_train;;
 pilots) stage_data;stage_train;stage_pilots;;
 formal) stage_data;stage_train;stage_formal;;
 diagnose) stage_diagnose;;
 report) stage_report;;
 math) stage_math;;
 late) stage_latest;;
 references) stage_data;stage_train;stage_references;;
 capacity) stage_data;stage_train;stage_references;stage_capacity;;
 subcover) stage_data;stage_train;stage_subcover;;
 jointcover) stage_data;stage_train;stage_jointcover;;
 lasers) stage_data;stage_train;stage_lasers;;
 rooms) stage_data;stage_train;stage_rooms;;
 order) stage_data;stage_order;;
 bins) stage_data;stage_train;stage_bins;;
 reserve) stage_data;stage_train;stage_reserve;;
 handoff) stage_data;stage_train;stage_handoff;;
 full|complete)
  stage_data;stage_train;stage_pilots;stage_formal;stage_diagnose;stage_report;stage_math;stage_latest
  if [[ "$mode" == complete ]];then
   stage_references;stage_capacity;stage_subcover;stage_jointcover;stage_lasers;stage_rooms
   pinned link_controls "$F/test_linkbook11.py"
   pinned cross_scope "$F/linkbook11.py"
   run_one exposure_pilot "$P" -u "$F/exposure11.py" --pilot
   run_one exposure_full "$P" -u "$F/exposure11.py"
   pinned exposure_tables "$F/exposure_table11.py"
   pinned initial_figures "$F/migration_plot11.py"
   stage_handoff
   stage_reserve_history
   stage_reserve
   stage_order
   stage_bins
   pinned result_index "$F/outcomes11.py"
  fi;;
esac
