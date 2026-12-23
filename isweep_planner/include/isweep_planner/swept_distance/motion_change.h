#pragma once
#include "oracle.h"
namespace isweep_planner {
namespace swept {
// Same duration, map and footprint. Bound the entire difference polynomial.
inline double motionChange(const Eigen::Matrix<double, 6, 3> &c, double T,
                           const Eigen::Matrix<double, 6, 3> &old, double oldT,
                           double radius) {
  if (T != oldT)
    return INFINITY;
  double result = 0;
  for (int i = 0; i <= 5; i++) {
    Q v = Q::Zero();
    double f = 1;
    for (int k = 0; k <= i; k++) {
      v += (c.row(k) - old.row(k)).transpose() * f;
      if (k < 5)
        f *= T * (i - k) / (5 - k);
    }
    if (!v.allFinite())
      return INFINITY;
    result = std::max(result, xy(v).norm() + radius * std::abs(v.z()));
  }
  return result;
}
} // namespace swept
} // namespace isweep_planner
