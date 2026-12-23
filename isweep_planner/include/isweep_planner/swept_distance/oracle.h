#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <isweep_planner/env/polygon_sdf.h>
#include <vector>
namespace isweep_planner {
namespace swept {
using V = Eigen::Vector2d;
using Q = Eigen::Vector3d;
using Polygon = std::vector<V>;
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
inline double H(double u) { return u * u * u * (10 + u * (-15 + 6 * u)); }
inline V xy(const Q &q) { return q.head<2>(); }
inline Eigen::Rotation2Dd R(double a) { return Eigen::Rotation2Dd(a); }
inline V body(Q q, V o) { return R(-q.z()) * (o - xy(q)); }
// u 为原 piece 归一化时间。两端一二阶导数为零，局部重建不传播。
struct Window {
  Q a, b;
  double l = 0, h = 1;
  Q pose(double u) const { return a + H(u) * (b - a); }
  double motion(double radius) const {
    return (xy(b) - xy(a)).norm() + radius * std::abs(b.z() - a.z());
  }
};
struct Answer {
  double d = 1e20, u = 0, elapsed = 0;
  bool valid = false;
  Q ga = Q::Zero(), gb = Q::Zero();
  V go = V::Zero(), closest = V::Zero();
  std::vector<double> minima;
};
// 对每个粗采样局部极小值分别黄金分割，同时保留所有采样点中的最优值和端点。
template <class F> Answer search(const Window &w, int n, int iterations, F f) {
  Answer r;
  std::vector<double> d(n + 1);
  auto eval = [&](double u) {
    double y = f(u);
    if (y < r.d) {
      r.u = u;
      r.d = y;
      r.valid = std::isfinite(y);
    }
    return y;
  };
  double step = (w.h - w.l) / n;
  for (int i = 0; i <= n; i++)
    d[i] = eval(w.l + i * step);
  for (int i = 0; i <= n; i++) {
    if ((i && d[i] > d[i - 1]) || (i < n && d[i] > d[i + 1]))
      continue;
    if (i && i < n && d[i] == d[i - 1] && d[i] == d[i + 1])
      continue;
    double lo = w.l + std::max(0, i - 1) * step,
           hi = w.l + std::min(n, i + 1) * step;
    for (int j = 0; j < iterations; j++) {
      double p = lo + .38196601125 * (hi - lo),
             q = lo + .61803398875 * (hi - lo);
      if (eval(p) < eval(q))
        hi = q;
      else
        lo = p;
    }
    r.minima.push_back(i == 0 ? w.l : i == n ? w.h : (lo + hi) / 2);
  }
  return r;
}
// 最近特征固定时的链式法则。不可微处取搜索选中的单支。
inline void pullback(Answer &r, Q q, V o, V grad, double u) {
  V g = R(q.z()) * grad, v = o - xy(q);
  Q dq(-g.x(), -g.y(), g.x() * v.y() - g.y() * v.x());
  r.ga += (1 - H(u)) * dq;
  r.gb += H(u) * dq;
  r.go += g;
}
struct Oracle {
  virtual Answer query(const Window &, V) const = 0;
  virtual ~Oracle() = default;
};
struct Geometry : Oracle {
  Polygon poly;
  int n, it;
  Geometry(Polygon p, int count, int refine)
      : poly(std::move(p)), n(count), it(refine) {}
  Answer query(const Window &w, V o) const override {
    auto t = Clock::now();
    auto sdf = [&](double u) {
      return queryPolygonSignedDistance(poly, body(w.pose(u), o));
    };
    Answer r =
        search(w, n, it, [&](double u) { return sdf(u).signed_distance; });
    Q q = w.pose(r.u);
    auto s = sdf(r.u);
    r.closest = xy(q) + R(q.z()) * s.closest_point;
    pullback(r, q, o, s.gradient, r.u);
    r.elapsed = ms(t);
    return r;
  }
};
// 每条边的直径圆覆盖整条线段。起点已在内部时无条件保留。
// 最大归一化速度 15/8，按半步运动界膨胀，不能用精化后的极小值排除不确定项。
inline bool screen(const Polygon &p, const Window &w, V o, double margin, int n,
                   std::vector<double> *times) {
  bool keep = queryPolygonSignedDistance(p, body(w.pose(w.l), o)).inside;
  for (size_t j = 0; j < p.size(); j++) {
    V c = (p[j] + p[(j + 1) % p.size()]) / 2;
    double radius = (c - p[j]).norm();
    auto f = [&](double u) { return (body(w.pose(u), o) - c).norm() - radius; };
    double bound = margin + 1.875 * w.motion(c.norm()) * (w.h - w.l) / (2 * n);
    bool hit = false;
    for (int i = 0; i <= n; i++)
      if (f(w.l + (w.h - w.l) * i / n) <= bound) {
        hit = true;
        break;
      }
    if (hit) {
      keep = true;
      if (times) {
        auto s = search(w, n, 10, f);
        times->insert(times->end(), s.minima.begin(), s.minima.end());
      }
    }
  }
  return keep;
}
} // namespace swept
} // namespace isweep_planner
