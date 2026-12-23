#pragma once
#include "oracle.h"
#include <array>

namespace isweep_planner {
namespace swept {
// 五个采样姿态在同一窗口的所有栅格间共享。包围盒只用于排除远点。
struct WindowScreen {
  V lo, hi;
  std::array<Eigen::Matrix2d, 5> inverse;
  std::array<Q, 5> poses;
  size_t evaluations = 0, excluded = 0;

  explicit WindowScreen(const Polygon &poly) : lo(poly.front()), hi(lo) {
    for (const V &v : poly) {
      lo = lo.cwiseMin(v);
      hi = hi.cwiseMax(v);
    }
  }

  void reset(const std::array<Q, 5> &q) {
    poses = q;
    for (int k = 0; k < 5; ++k)
      inverse[k] = R(-q[k].z()).toRotationMatrix();
  }

  // 只需判断是否越过阈值。命中后无需继续求五点最小值。
  // 保留原来的扣减顺序，避免恰在阈值处改变判定。
  double lowerUntil(const Polygon &poly, const V &o, double cell,
                    double inflation, double threshold, double limit) {
    double best = 1e20;
    const double pad = std::max(0., limit + cell + inflation) + 1e-10;
    for (int k : {2, 0, 4, 1, 3}) {
      V x = inverse[k] * (o - xy(poses[k]));
      if ((x.array() < lo.array() - pad).any() ||
          (x.array() > hi.array() + pad).any()) {
        ++excluded;
        continue;
      }
      ++evaluations;
      best =
          std::min(best, queryPolygonSignedDistance(poly, x).signed_distance -
                             cell - inflation);
      if (best <= threshold)
        break;
    }
    return best;
  }
};
} // namespace swept
} // namespace isweep_planner
