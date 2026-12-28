#pragma once
#include "bounds.h"
namespace mf2 {
using Eight = std::array<double, 8>;
struct Loss {
  Eight derivative{};
  double cost = 0, bias = 0;
  int winner = -1;
  Loss(const Eight &d, const Eight &weights, double safe, int mode,
       double beta) {
    for (int k = 0; k < 8; k++)
      if (std::isfinite(d[k]) && (winner < 0 || d[k] < d[winner]))
        winner = k;
    if (winner < 0)
      return;
    if (mode == 2) {
      for (int k = 0; k < 8; k++) {
        double h = std::max(0., safe - d[k]);
        cost += weights[k] * h * h;
        derivative[k] = -2 * weights[k] * h;
      }
    } else {
      double m = d[winner];
      if (mode == 1) {
        double sum = 0;
        for (int k = 0; k < 8; k++)
          sum += (derivative[k] = std::exp(-beta * (d[k] - m)));
        bias = std::log(sum) / beta;
        for (auto &a : derivative)
          a /= sum;
      } else
        derivative[winner] = 1;
      double h = std::max(0., safe - m + bias);
      cost = h * h;
      for (auto &a : derivative)
        a *= -2 * h;
    }
  }
};
inline Q poseGrad(Q q, V o, V g) {
  V r = o - xy(q);
  return Q(-g.x(), -g.y(), g.x() * r.y() - g.y() * r.x());
}
} // namespace mf2
