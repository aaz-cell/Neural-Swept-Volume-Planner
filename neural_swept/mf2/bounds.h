#pragma once
#include <array>
#include <isweep_planner/swept_distance/oracle.h>
namespace mf2 {
using namespace isweep_planner::swept;
using C = Eigen::Matrix<double, 6, 3, Eigen::RowMajor>;
using B = Eigen::Matrix<double, 6, 1>;
inline B basis(double t, int order = 0) {
  B b = B::Zero();
  double p = 1;
  for (int i = order; i < 6; ++i) {
    b[i] = p * (order == 0 ? 1 : order == 1 ? i : i * (i - 1));
    p *= t;
  }
  return b;
}
struct Segment {
  C c;
  double T;
  V v = V::Zero();
  Segment(const C &coeff, double duration) : c(coeff), T(duration) {
    // Same degree-four derivative hull as MF1 Piece::bounds, for independent
    // yaw.
    for (int i = 0; i <= 4; i++) {
      Q x = Q::Zero();
      double f = 1;
      for (int k = 0; k <= i; k++) {
        x += c.row(k + 1).transpose() * ((k + 1) * f);
        if (k < 4)
          f *= T * (i - k) / (4 - k);
      }
      if (!x.allFinite() || !(T > 0)) {
        v.setConstant(INFINITY);
        return;
      }
      v = v.cwiseMax(V(xy(x).norm(), std::abs(x.z())));
    }
  }
  Q at(double t, int order = 0) const {
    return c.transpose() * basis(t, order);
  }
  double speed(double r) const { return v.x() + r * v.y(); }
};
struct Ball {
  V center;
  double r;
  double lower(const Segment &p, V o, double l, double h, int depth,
               double threshold, double tol) const {
    if (!p.v.allFinite())
      return -INFINITY;
    double m = .5 * (l + h), delta = p.speed(center.norm()) * (h - l) * .5;
    double mid = (body(p.at(m), o) - center).norm() - r;
    double lb = mid - delta - 1e-9;
    if (!std::isfinite(lb))
      return -INFINITY;
    // Any midpoint witness inside the threshold makes further subdivision
    // unnecessary.
    if (depth <= 0 || delta <= tol || lb > threshold || mid <= threshold)
      return lb;
    return std::min(lower(p, o, l, m, depth - 1, threshold, tol),
                    lower(p, o, m, h, depth - 1, threshold, tol));
  }
};
} // namespace mf2
