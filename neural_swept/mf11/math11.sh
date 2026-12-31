# Additional measurements, arithmetic cross-checks and constructive bounds.
# Sourced by reproduce11.sh after the original reproduction through 11.52.
certify_file_groups(){
 local tube=$1
 shift
 export MF11_TUBE="$tube"
 local batch split
 for batch in "$@";do
   read -ra names <<< "$batch"
   split=${names[0]}
   pinned "cert_${tube}_${names[1]}" "$F/dyadic11.py" "$split" "${names[@]:1}"
 done
}
stage_math(){
 [[ -e "$O/done/figures" && -e "$O/done/holdout_bound" && -f "$O/window_audit.csv" ]] || {
   echo 'Full base, temporal bounds and figures required. Run full first.' >&2
   return 1
 }
 run_one dependencies "$P" -c "import clarabel,mpmath,osqp;print(clarabel.__version__,mpmath.__version__,osqp.__version__)"
 local b
 for b in build_dyadic build_angle build_outer build_door;do
   run_one "$b" bash "$F/$b.sh"
 done
 export MF11_TUBE=isotropic
 pinned isotropic_test "$F/test_dyadic.py"
 export MF11_TUBE=axial
 pinned axial_test "$F/test_dyadic.py"
 run_one arithmetic taskset -c "$MF11_CPU" bash "$F/arithmetic11.sh"
 pinned navcut "$F/navcut11.py"
 pinned door_test "$F/door11.py" test
 pinned dev_math "$F/integer11.py" window:dev route:dev
 pinned dev_qp "$F/subproblem11.py" test dev:timed dev:diagnostic
 pinned dev_graph "$F/angle11.py" test dev
 pinned dev_wave "$F/wave11.py" test dev
 pinned dev_cut "$F/door11.py" dev
 run_one city_manifest "$P" -u "$F/city11.py" freeze
 pinned math_new "$F/integer11.py" window:original window:unseen window:sealed window:ros2 route:original route:unseen route:sealed
 pinned qp_new "$F/subproblem11.py" original:timed original:diagnostic
 pinned wave_new "$F/wave11.py" original unseen sealed ros2
 pinned city_new "$F/city11.py" window route report
 pinned door_new "$F/door11.py" original sealed unseen
 pinned summary_math "$F/postmath11.py"
 pinned last_cone "$F/cone11.py"
 pinned closure "$F/closure11.py"
 pinned negative "$F/outer_int11.py" test original unseen sealed
 pinned lengths "$F/outer_length11.py"
 pinned detours "$F/detour11.py"
 pinned door_concordance "$F/door11.py" verify
 local historical=(
  'original clock_original cert_original dual_full joint_original'
  'unseen clock_unseen cert_unseen joint_unseen'
  'ros2 clock_ros2 cert_ros2'
  'sealed sealed_window sealed_route clock_sealed'
 )
 certify_file_groups isotropic "${historical[@]}"
 certify_file_groups axial "${historical[@]}"
 pinned ab_tube "$F/audit_ab11.py"
 certify_file_groups axial \
  'original parity_original allroute_original boundwindow_original boundroute_original qp_original_timed qp_original_diagnostic wave_original door_original' \
  'sealed parity_sealed allroute_sealed boundwindow_sealed boundroute_sealed wave_sealed door_sealed' \
  'unseen boundwindow_unseen boundroute_unseen wave_unseen door_unseen' \
  'ros2 boundwindow_ros2 wave_ros2' 'city city_window city_route' \
  'dev boundwindow_dev boundroute_dev qp_dev_timed qp_dev_diagnostic angle_dev wave_dev door_dev'
 pinned envelope_summary "$F/dyadic11.py" summary
 pinned intervals "$F/witness11.py"
 pinned figures_paper "$F/baseplots11.py"
}
