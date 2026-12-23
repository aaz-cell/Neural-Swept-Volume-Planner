#pragma once
#include "selective.h"
#include <map>
namespace isweep_planner {
namespace swept {
// 每个 Plan 任务在当前线程内保存候选的初始分窗，RViz 只显示最终入选者。
struct Preview {
  struct Span {
    double start, end;
    int level;
  };
  Trajectory initial;
  std::vector<Span> spans;
  int queries = 0, terms = 0;
  bool loaded = false, strict = false;
};
extern thread_local std::map<int, Preview> previews;
extern thread_local int candidate;
Trajectory localMinco(const std::string &mode, const GridMap &map,
                      const std::vector<Eigen::Vector2d> &poly,
                      const std::vector<SE2State> &path, const Gate &gate,
                      const std::function<bool()> &expired,
                      const std::string &config);
} // namespace swept
} // namespace isweep_planner
