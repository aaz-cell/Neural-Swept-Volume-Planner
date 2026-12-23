#pragma once
#include <functional>
#include <isweep_planner/core/common.h>
namespace isweep_planner {
class GridMap;
namespace swept {
inline bool enabled(const std::string &m) {
  return m == "geometric_selective" || m == "geometric_swept" ||
         m == "neural_selective" || m == "neural_hybrid";
}
using Gate = std::function<bool(const Trajectory &, double *, std::string *)>;
Trajectory optimize(const std::string &mode, const GridMap &map,
                    const std::vector<Eigen::Vector2d> &poly,
                    const std::vector<SE2State> &path, const Gate &gate,
                    const std::function<bool()> &expired);
} // namespace swept
} // namespace isweep_planner
