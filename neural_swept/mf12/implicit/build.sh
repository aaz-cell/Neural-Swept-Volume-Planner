#!/usr/bin/env bash
# Build in a disposable archive. No writes to upstream checkout.
set -eo pipefail
cd "$(dirname "$0")/../../.."
U="$PWD/results/mf12/vendor/implicit"
O="$PWD/results/mf12/implicit"
F="$PWD/neural_swept/mf12/implicit"
commit=f18fd9104c8126adfb07878f4a719fad9d63d4c3
test -d "$U/.git" || git clone --no-checkout https://github.com/ZJU-FAST-Lab/Implicit-SVSDF-Planner.git "$U"
mkdir -p "$O/logs" "$O/ws"
export ROS_HOME="$O/ros_home" ROS_LOG_DIR="$O/logs"
source /opt/ros/noetic/setup.bash
cd "$O/ws"
if ! test -f .prepared; then
  git -C "$U" archive "$commit" | tar -x
  sed -i 's/c++14/c++17/g' src/{utils,map_manager,swept_volume,planner_algorithm,plan_manager}/CMakeLists.txt
  echo "$commit" > .prepared
fi
grep -qx "$commit" .prepared
make -C src/utils/include/utils -j3
common=(-DPYTHON_EXECUTABLE=/usr/bin/python3 '-DCATKIN_WHITELIST_PACKAGES=utils;map_manager;swept_volume;planner_algorithm;plan_manager' -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -j4)
catkin_make "${common[@]}" --make-args utils_generate_messages_cpp
catkin_make "${common[@]}" --make-args plan_manager globalmap_gene_node
python3 "$F/compile_query.py"
bash "$F/compile_lmbm.sh"
