# Sourced by phases11.sh. The two independent checks for .131 and .114
# deliberately run in Python isolated mode. Failed stages are never marked done.
stage_lasers(){
 local b
 # Test the two independent accelerations in a common frozen problem.
 run_one build_reference bash "$F/build_reference.sh"
 run_one build_bend bash "$F/build_bend.sh"
 build_latest
 run_one maps2_freeze "$P" -u "$F/maps2.py" freeze
 pinned junction_inputs "$F/junction11.py" freeze
 pinned third_inputs "$F/transferturn11.py" freeze
 pinned fourth_inputs "$F/even4.py"
 pinned factorial "$F/factor11.py" test dev original even4
 certify_file_groups axial 'dev factor_dev' 'original factor_original' 'even4 factor_even4'
 prepare_bonn
 pinned laser_open "$F/bonn11.py" window route
 certify_file_groups axial 'bonn bonn_window bonn_route'
 run_one laser_outer "$P" -u "$F/bonn_bounds11.py" classify book
 for b in pages bands_route cornerlinks phase strand tether;do
   run_one "build_$b" bash "$F/build_$b.sh"
 done
 for b in pages bands_route cornerlinks pull phase guard;do
   pinned "laser_$b" "$F/${b}11.py" test ros2 bonn
 done
 run_one laser_fine "$P" -u "$F/bonn_extra11.py" outer
 pinned laser_unlimited "$F/bonn_extra11.py" window
 pinned laser_angles "$F/angular11.py" test ros2 bonn
 certify_file_groups axial \
  'bonn bonn_extra_window pages_bonn_route bands_bonn_route cornerlinks_bonn_route pull_bonn_route phase_bonn_route guard_bonn_route angular_bonn_route' \
  'ros2 pages_ros2_route bands_ros2_route cornerlinks_ros2_route pull_ros2_route phase_ros2_route guard_ros2_route angular_ros2_route'
 pinned laser_review "$F/bonn_extra11.py" book
 run_one laser_new_queries "$P" -u "$F/laserhold11.py" freeze test
 pinned laser_transfer "$F/laserhold11.py" window route
 certify_file_groups axial 'laserhold laserhold_window laserhold_route'
 # No offline result below can modify the online success tables above.
 pinned laser_yaw "$F/yawcase11.py"
 pinned laser_notch "$F/slit11.py"
 run_one laser_projection "$P" -u "$F/strand11.py" test first next replay
 run_one laser_refit "$P" -u "$F/weave11.py" test run
 pinned laser_bridge "$F/caliper11.py"
 pinned laser_proofs -I "$F/caliper_check11.py" "$O" "$MF11_BONN"
 run_one laser_book "$P" -u "$F/laserbook11.py"
 pinned laser_repeat "$F/extension11.py" window
 certify_file_groups axial 'laserhold laserextra_window'
 run_one laser_disjoint "$P" -u "$F/extension11.py" outer diagnose
 run_one laser_tether "$P" -u "$F/tether11.py" test 0 1
 run_one laser_splice "$P" -u "$F/spliceproof11.py" test 0 1 book
 run_one laser_pulses "$P" -u "$F/pulse11.py" test 0 1
 run_one laser_turn "$P" -u "$F/charge11.py" test run
 run_one laser_evidence "$P" -u "$F/provenance11.py"
 stage_stencil
 stage_graph activegraph ros2 bonn laserhold
 stage_subtract
 stage_graph shellgraph ros2 bonn laserhold
 pinned laser_plots "$F/indoor_plot11.py" core
 pinned laser_final "$F/dyadic11.py" summary
 if [[ -f "$O/done/verify_book" ]];then
   pinned laser_extended_book "$F/verify_book11.py"
   pinned laser_extended_targets "$F/targets11.py"
 fi
}

prepare_bonn(){
 export MF11_BONN="${MF11_BONN:-$O/raw/2dslam.zip}"
 if [[ ! -f "$MF11_BONN" ]]; then
  if [[ "$MF11_BONN" != "$O/raw/2dslam.zip" ]];then
   echo "Missing supplied MF11_BONN file" >&2;return 1
  fi
  mkdir -p "$O/raw"
  run_one archive_bonn curl -fL -C - --retry 3 'https://www.ipb.uni-bonn.de/html/projects/kuang2023ral/2dslam.zip' -o "$MF11_BONN"
 fi
 # The reader validates SHA-256 before decoding any archive entry.
 run_one laser_inputs "$P" -u "$F/bonn11.py" freeze test
}
