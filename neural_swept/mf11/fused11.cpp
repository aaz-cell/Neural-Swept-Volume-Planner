// MF10's two independent temporal schedules on the original controls.
// Keep the same levels, buffer, refusal tests and work limits. No optimiser
// or interval-auditor code is used in either floating point test.
#include "review11.cpp"
#ifdef MF11_RUN_DISTANCE
#include "runs11.hpp"
#endif
#include <array>
#include <stdexcept>
#include <utility>
namespace schedules {
using Pose = std::array<double, 3>;
using Span = std::array<Pose, 6>;
#ifdef MF11_RUN_DISTANCE
using Distance = MF11_RUN_DISTANCE;
#else
using second_distance::Distance;
#endif
constexpr double delta = .09, pad = 1.e-8;
struct Pair {
  Span a, b;
};
inline Pair split(const Span &s) {
  Span z = s;
  Pair u;
  for (int i = 0; i <= 5; ++i) {
    u.a[i] = z[0];
    u.b[5 - i] = z[5 - i];
    for (int j = 0; j < 5 - i; ++j)
      for (int k = 0; k < 3; ++k)
        z[j][k] = (z[j][k] + z[j + 1][k]) * .5;
  }
  return u;
}
struct Evaluator {
  Distance geom;
  double ox, oy, cos0, sin0, radius;
  const double *body;
  int vertices;
  long long counter = 0;
  double dist(const Pose &p) {
    ++counter;
    double a = p[0] - ox, b = p[1] - oy;
    if (!(std::max(std::abs(a), std::abs(b)) < 1e8 && std::abs(p[2]) < 1e8))
      throw std::domain_error("pose");
    double d = geom.one(a * cos0 + b * sin0, b * cos0 - a * sin0, p[2] - angle,
                        body, vertices);
    if (!std::isfinite(d))
      throw std::domain_error("distance");
    return d - 1.e-10;
  }
  double angle = 0;
  double bound(const Pose &p, const Pose &r, double scale) {
    double dx = (p[0] - r[0]) * scale, dy = (p[1] - r[1]) * scale,
           dz = (p[2] - r[2]) * scale;
    double result = std::sqrt(dx * dx + dy * dy) + radius * std::abs(dz);
    if (!std::isfinite(result))
      throw std::domain_error("displacement");
    return result;
  }
  int certify(std::vector<Span> a, int depth, double &lower, double &upper) {
    lower = upper = std::numeric_limits<double>::infinity();
    long long init = counter;
    std::vector<Span> next, other;
    for (int j = 0; j <= depth; ++j) {
      next.clear();
      other.clear();
      double worst = std::numeric_limits<double>::infinity();
      for (const Span &s : a) {
        Pair cuts = split(s);
        const Pose &mid = cuts.b[0];
        double d = dist(mid);
        upper = std::min(d, upper);
        double margin = 0;
        for (auto &p : s)
          margin = std::max(margin, bound(p, mid, 1.));
        double lo = d - margin - pad;
        worst = std::min(worst, lo);
        if (lo < delta) {
          next.push_back(cuts.a);
          other.push_back(cuts.b);
        } else
          lower = std::min(lower, lo);
      }
      if (upper < delta) {
        lower = -std::numeric_limits<double>::infinity();
        return 0;
      }
      if (next.empty())
        return 1;
      if (j == depth || counter - init > 30000) {
        lower = std::min(lower, worst);
        return 2;
      }
      next.insert(next.end(), other.begin(), other.end());
      a.swap(next);
    }
    throw std::domain_error("schedule");
  }
  int dense(const std::vector<Span> &ctrl, const double *c, const double *t) {
    std::vector<double> speed(ctrl.size(), 0.);
    std::vector<int> pending;
    for (size_t j = 0; j < ctrl.size(); ++j) {
      pending.push_back(int(j));
      for (int k = 0; k < 5; ++k) {
        Pose v;
        for (int p = 0; p < 3; ++p)
          v[p] = (ctrl[j][k + 1][p] - ctrl[j][k][p]) * 5. / t[j];
        speed[j] = std::max(speed[j], bound(v, Pose{}, 1.));
      }
    }
    for (int n : {16, 64, 256, 1024}) {
      std::vector<int> keep;
      bool hit = false;
      for (int j : pending) {
        double min_d = std::numeric_limits<double>::infinity();
        const double *coef = c + 18 * j;
        for (int i = 0; i < n; ++i) {
          double x = t[j] * (i + .5) / n;
          Pose p;
          for (int d = 0; d < 3; ++d) {
            p[d] = coef[15 + d];
            for (int k = 4; k >= 0; --k)
              p[d] = p[d] * x + coef[3 * k + d];
          }
          min_d = std::min(min_d, dist(p));
        }
        hit |= min_d < delta;
        if (min_d - speed[j] * t[j] / (2 * n) - pad < delta)
          keep.push_back(j);
      }
      if (hit)
        return 3;
      if (keep.empty())
        return 1;
      pending.swap(keep);
    }
    std::vector<Span> hard;
    for (int j : pending)
      hard.push_back(ctrl[j]);
    double lo, hi;
    return certify(std::move(hard), 14, lo, hi) == 1 ? 1 : 3;
  }
};
} // namespace schedules
extern "C" int fused11(const unsigned char *map, int h, int w, double pitch,
                       int disc, const double *origin, const double *body,
                       int n, double radius, const double *c, const double *t,
                       const double *b, int num, double *result,
                       std::int64_t *info) {
  using namespace schedules;
  try {
    if (h <= 0 || w <= 0 || !(pitch > 0 && radius > 0) || n < 3 || num < 1 ||
        num > 100000)
      return -1;
    Evaluator test{Distance{map, h, w, pitch, disc != 0,
                            std::vector<second_distance::Edge>(n)},
                   origin[0],
                   origin[1],
                   std::cos(origin[2]),
                   std::sin(origin[2]),
                   radius,
                   body,
                   n};
    test.angle = origin[2];
    std::vector<Span> s(num);
    for (int j = 0; j < num; ++j)
      for (int k = 0; k < 6; ++k)
        for (int p = 0; p < 3; ++p)
          s[j][k][p] = b[18 * j + 3 * k + p];
    int code = test.certify(s, 11, result[0], result[1]);
    info[0] = test.counter;
    if (code == 1)
      code = test.dense(s, c, t);
    info[1] = test.counter;
    info[2] = test.geom.pairs;
    info[3] = test.geom.cells;
    return code;
  } catch (...) {
    return -1;
  }
}
