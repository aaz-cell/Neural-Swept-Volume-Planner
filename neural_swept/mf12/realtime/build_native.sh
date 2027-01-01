#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
source /opt/ros/noetic/setup.bash
cd "$R"
mkdir -p native
# Never generate or overwrite files in vendor/.
if [ ! -d native/src ]; then git -C "$U" archive HEAD src | tar xf - -C native; fi
find native/src -name CMakeLists.txt -type f -exec sed -i \
    -e 's/std=c++14/std=c++17/g' -e 's/CMAKE_CXX_STANDARD 14/CMAKE_CXX_STANDARD 17/g' {} +
(
   cd "$U"
   for i in $(git ls-files '*CMakeLists.txt'); do
       diff -u --label "a/$i" --label "b/$i" "$i" "$R/native/$i" || test "$?" = 1
   done
) > "$R/native_cxx17.patch"
(
   cd native/src/utils/include/utils
   make -B -j3
) > "$R/logs/lmbm.log" 2>&1
cd native
{
    catkin_make robotstatemsgs_generate_messages -j3 -DCATKIN_ENABLE_TESTING=OFF \
        -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    catkin_make -j3
} > "$R/logs/catkin_reproduction.log" 2>&1
(
    cd "$U"
    git ls-files -z '*.cpp' '*.hpp' '*.h' '*.launch' '*.yaml' | xargs -0 sha256sum
) > "$R/official_sources.sha256"
sha256sum --check "$R/official_sources.sha256" > "$R/logs/source_check.log"
sha256sum devel/lib/{libplanner_algorithm.so,libswept_volume.so,plan_manager/global_planning} | tee "$R/binaries.sha256"
