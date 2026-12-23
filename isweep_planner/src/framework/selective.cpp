#include <isweep_planner/swept_distance/minco_local.h>
#include <iomanip>
#include <isweep_planner/env/grid_map.h>
#include <isweep_planner/swept_distance/neural.h>
#include <isweep_planner/swept_distance/selective.h>
#include <ros/package.h>
#include <set>
#include <yaml-cpp/yaml.h>
namespace isweep_planner {
namespace swept {
namespace {
double clamp(double a, double l, double h) {
  return std::min(h, std::max(l, a));
}
struct Config {
#define PARAM(k) double k = y[#k].as<double>()
  YAML::Node y;
  PARAM(spacing);
  PARAM(turn);
  PARAM(arc);
  PARAM(translation);
  PARAM(seconds);
  PARAM(rotation);
  PARAM(bend);
  PARAM(safe);
  PARAM(activate);
  PARAM(release);
  PARAM(screen);
  PARAM(severe);
  PARAM(guard);
  PARAM(coarse);
  PARAM(fine);
  PARAM(refine);
  PARAM(outer);
  PARAM(inner);
  PARAM(step);
  PARAM(smooth);
  PARAM(obstacle);
  PARAM(dynamic);
  PARAM(reference);
  PARAM(time);
  PARAM(velocity);
  PARAM(acceleration);
  PARAM(omega);
  PARAM(alpha);
#undef PARAM
  explicit Config(const std::string &path) : y(YAML::LoadFile(path)) {
    for (auto v : y) {
      double a = v.second.as<double>();
      if (!std::isfinite(a) || a < 0)
        throw std::runtime_error("invalid swept config");
    }
    if (std::min({spacing, turn, arc, translation, seconds, rotation, bend,
                  velocity, acceleration, omega, alpha}) <= 0 ||
        std::min({coarse, fine, outer, inner}) < 1 || safe > activate ||
        activate > release || release > screen)
      throw std::runtime_error("invalid swept thresholds");
  }
  // 五次 smoothstep 的速度和加速度峰值，时间取可行下界。
  double duration(Q d) const {
    double s = xy(d).norm(), a = std::abs(d.z());
    return std::max({.35, 1.875 * s / velocity,
                     std::sqrt(5.774 * s / acceleration), 1.875 * a / omega,
                     std::sqrt(5.774 * a / alpha)});
  }
  double regular(Q d, double dt) const {
    double excess = 0;
    for (auto k : {1.875 * xy(d).norm() / dt - velocity,
                   5.774 * xy(d).norm() / (dt * dt) - acceleration,
                   1.875 * std::abs(d.z()) / dt - omega,
                   5.774 * std::abs(d.z()) / (dt * dt) - alpha})
      excess += std::pow(std::max(0., k), 2);
    return smooth * 720 * d.squaredNorm() / std::pow(dt, 5) + time * dt +
           dynamic * excess;
  }
};
using Nodes = std::vector<Q>;
Trajectory build(const Nodes &q, const std::vector<double> &dt) {
  Trajectory tr;
  for (size_t i = 0; i < dt.size(); i++) {
    PolyPiece p;
    YawPolyPiece y;
    p.duration = y.duration = dt[i];
    p.coeffs.col(0) = xy(q[i]);
    y.coeffs(0) = q[i].z();
    Q d = q[i + 1] - q[i];
    for (int j = 3; j <= 5; j++) {
      Q v = d * (j == 3 ? 10 : j == 4 ? -15 : 6) / std::pow(dt[i], j);
      p.coeffs.col(j) = xy(v);
      y.coeffs(j) = v.z();
    }
    tr.pos_pieces.push_back(p);
    tr.yaw_pieces.push_back(y);
  }
  return tr;
}
struct CriticalRegion {
  int piece, id, cell, edge;
  Window w;
  V obstacle;
  Answer truth;
  double start, dt;
  bool active;
};
struct Stats {
  int geo = 0, net = 0, fallback = 0, used = 0;
  double gm = 0, nm = 0;
  Answer exact(const Geometry &g, const Window &w, V o) {
    auto r = g.query(w, o);
    geo++;
    gm += r.elapsed;
    return r;
  }
};
} // namespace
Trajectory optimize(const std::string &mode, const GridMap &map,
                    const Polygon &p, const std::vector<SE2State> &path,
                    const Gate &gate, const std::function<bool()> &expired) {
  if (path.size() < 2 || p.size() < 3)
    return {};
  const char *cfg = getenv("NS_CONFIG");
  if (cfg && YAML::LoadFile(cfg)["minco"].as<bool>(false))
    return localMinco(mode, map, p, path, gate, expired, cfg);
  Config c(cfg ? cfg
               : ros::package::getPath("isweep_planner") +
                     "/config/neural_swept.yaml");
  Geometry g(p, c.fine, c.refine);
  Stats stats;
  bool neural = mode.find("neural") == 0, loaded = false;
  Neural mlp;
  loaded = neural && mlp.load(getenv("NS_MODEL"), p);
  const Oracle *net = loaded ? &mlp : nullptr;
  double radius = 0;
  for (auto v : p)
    radius = std::max(radius, v.norm());
  const double cell = map.resolution() / std::sqrt(2.);
  Nodes q{{path.front().x, path.front().y, path.front().yaw}};
  for (size_t j = 1; j < path.size(); j++) {
    Q a = q.back(), d = Q(path[j].x, path[j].y, path[j].yaw) - a;
    d.z() = std::remainder(d.z(), 2 * M_PI);
    if (d.norm() < 1e-8)
      continue;
    int k = std::max(1, int(std::ceil(std::max(xy(d).norm() / c.spacing,
                                               std::abs(d.z()) / c.turn))));
    for (int b = 1; b <= k; b++)
      q.push_back(a + d * (double(b) / k));
  }
  if (q.size() < 2)
    return {};
  if (q.size() == 2)
    q.insert(q.begin() + 1, ((q[0] + q[1]) / 2).eval());
  const Nodes ref = q;
  int n = q.size() - 1;
  std::vector<double> dt(n);
  std::set<int> prior, ever;

  std::ofstream trace;
  if (auto file = getenv("NS_TRACE"))
    trace.open(file, std::ios::app);
  trace << std::setprecision(13) << "candidate " << mode << " " << loaded << " "
        << cell << "\n";
  for (auto v : p)
    trace << "vertex " << v.transpose() << "\n";
  Trajectory best;
  for (int pass = 0; pass <= c.outer && !expired(); pass++) {
    double start = 0, worst = 1e20;
    double suspect = NAN;
    int id = 0;
    std::set<int> active, free;
    std::vector<CriticalRegion> regions;
    for (int i = 0; i < n; i++) {
      if (expired()) {
        trace << "deadline " << pass << "\n";
        goto finish;
      }
      Q a = q[i], b = q[i + 1], d = b - a;
      dt[i] = c.duration(d);
      double s = xy(d).norm(), angle = std::abs(d.z()), bend = 0;
      if (i && s > 1e-9) {
        V prev = xy(a - q[i - 1]);
        if (prev.norm() > 1e-9)
          bend = std::acos(clamp(prev.normalized().dot(xy(d) / s), -1., 1.));
      }
      int count = std::max(
          1,
          int(std::ceil(std::max({1.875 * s / c.arc, 1.875 * s / c.translation,
                                  dt[i] / c.seconds, 1.875 * angle / c.rotation,
                                  bend / c.bend}))));
      trace << "piece " << pass << " " << i << " " << start << " " << dt[i]
            << " " << a.transpose() << " " << b.transpose() << "\n";
      for (int j = 0; j < count; j++, id++) {
        Window w{a, b, double(j) / count, double(j + 1) / count};
        Q l = w.pose(w.l), h = w.pose(w.h);
        double pad = radius + cell + c.screen;
        V lo = xy(l).cwiseMin(xy(h)) - V::Constant(pad),
          hi = xy(l).cwiseMax(xy(h)) + V::Constant(pad);
        auto L = map.worldToGrid(lo.x(), lo.y()),
             U = map.worldToGrid(hi.x(), hi.y());
        double minimum = 1e20;
        for (int x = std::max(0, L.x); x <= std::min(map.width() - 1, U.x); x++)
          for (int y = std::max(0, L.y); y <= std::min(map.height() - 1, U.y);
               y++) {
            if (!map.isRawOccupied(x, y))
              continue;
            V o = map.gridToWorld(x, y);
            std::vector<double> times;
            if (!screen(p, w, o, cell + c.screen, c.coarse, &times))
              continue;
            auto r = stats.exact(g, w, o);
            if (!r.valid)
              return {};
            double dist = r.d - cell;
            // 最近粗采样点的半步运动界。仅在不能排除方格相交时加密。
            double uncertainty =
                1.875 * w.motion(radius) * (w.h - w.l) / (2 * c.fine);
            if (dist <= uncertainty && dist > 0) {
              Geometry dense(p, int(c.fine) * 8, c.refine);
              r = stats.exact(dense, w, o);
              dist = r.d - cell;
              uncertainty /= 8;
            }
            if (dist <= uncertainty && !std::isfinite(suspect))
              suspect = start + r.u * dt[i];
            minimum = std::min(minimum, dist);
            int edge = -1;
            double near = 1e20;
            V point = body(w.pose(r.u), r.closest);
            for (size_t e = 0; e < p.size(); e++) {
              V v = p[(e + 1) % p.size()] - p[e];
              double ds = (point - p[e] -
                           v * clamp(v.dot(point - p[e]) /
                                         std::max(1e-15, v.squaredNorm()),
                                     0., 1.))
                              .norm();
              if (ds < near) {
                edge = e;
                near = ds;
              }
            }
            bool on = dist < (prior.count(i) ? c.release : c.activate);
            if (on)
              active.insert(i);
            regions.push_back({i, id, map.linearIndex(x, y), edge, w, o, r,
                               start, dt[i], on});
            trace << "hit " << pass << " " << id << " " << i << " " << edge
                  << " " << map.linearIndex(x, y) << " " << o.transpose() << " "
                  << r.closest.transpose() << " " << r.go.transpose() << " "
                  << r.d << " " << r.u << " " << start + r.u * dt[i] << " "
                  << on << "\n";
            for (double u : times)
              trace << "broad " << pass << " " << id << " "
                    << map.linearIndex(x, y) << " " << u << "\n";
            for (double u : r.minima)
              trace << "minimum " << pass << " " << id << " "
                    << map.linearIndex(x, y) << " " << u << "\n";
          }
        worst = std::min(worst, minimum);
        trace << "window " << pass << " " << id << " " << i << " " << w.l << " "
              << w.h << " " << start + w.l * dt[i] << " " << start + w.h * dt[i]
              << " " << minimum << " " << xy(h - l).norm() << " "
              << std::abs(h.z() - l.z()) << "\n";
      }
      start += dt[i];
    }
    auto tr = build(q, dt);
    double ft = NAN;
    std::string why;
    bool ok = gate(tr, &ft, &why);
    if (ok && std::isfinite(suspect)) {
      ok = false;
      ft = suspect;
      why = "unresolved swept grid cell";
    }
    trace << "gate " << pass << " " << ok << " " << ft << " " << why << "\n";
    if (ok) {
      best = tr;
      if (worst >= c.safe - 1e-4 || active.empty())
        break;
    } else {
      // 后续尝试失败时保留上一个通过双重门控的版本。

      double t = 0;
      for (int i = 0; i < n; i++) {
        t += dt[i];
        if (ft <= t) {

          active.insert(i);
          break;
        }
      }
    }
    if (pass >= c.outer || active.empty() ||
        (mode == "neural_hybrid" && worst < -c.severe && !ok))
      break;
    prior = active;
    // 支撑点同时影响左右两段。集合并集自动合并相交及相邻保护带。
    for (int i : active)
      for (int k = std::max(1, i - int(c.guard) - (ok ? 0 : pass));
           k <= std::min(n - 1, i + 1 + int(c.guard) + (ok ? 0 : pass)); k++)
        free.insert(k);
    if (free.empty())
      break;
    ever.insert(free.begin(), free.end());
    for (int k : free)
      trace << "free " << pass << " " << k << "\n";
    for (int iter = 0; iter < c.inner && !expired(); iter++) {
      Nodes grad(n + 1, Q::Zero());
      // 固定本轮窗口和障碍物，内层重新计算当前距离。每个窗口每格仅一次。
      for (auto &z : regions) {
        int i = z.piece;
        if (!free.count(i) && !free.count(i + 1))
          continue;
        Window w{q[i], q[i + 1], z.w.l, z.w.h};
        Answer r;
        if (neural && net) {
          r = net->query(w, z.obstacle);
          stats.nm += r.elapsed;
          // 关键时刻由独立几何检测给出。拒绝明显偏离本轮几何锚点的预测。
          r.u = z.truth.u;
          if (std::abs(r.d - z.truth.d) > .1)
            r.valid = false;
          if (r.valid) {
            stats.net++;
            if (iter == 0)
              trace << "prediction " << pass << " " << z.id << " " << z.cell
                    << " " << z.truth.d << " " << r.d << "\n";
          }
        }
        if (!r.valid) {
          if (neural)
            stats.fallback++;
          r = stats.exact(g, w, z.obstacle);
        } else if (r.d < c.safe + cell &&
                   (free.count(i) ? r.ga.norm() : 0) +
                           (free.count(i + 1) ? r.gb.norm() : 0) >
                       1e-10)
          stats.used++;
        double f = -2 * c.obstacle * std::max(0., c.safe + cell - r.d);
        grad[i] += f * r.ga;
        grad[i + 1] += f * r.gb;
      }
      // 低维正则项中心差分，碰撞项使用解析链式梯度。
      for (int i = 0; i < n; i++)
        if (free.count(i) || free.count(i + 1)) {
          Q d = q[i + 1] - q[i];
          auto cost = [&](Q v) {
            return c.regular(v, dt[i]) + c.time * (c.duration(v) - dt[i]);
          };
          for (int k = 0; k < 3; k++) {
            Q e = 1e-5 * Q::Unit(k);
            double f = (cost(d + e) - cost(d - e)) / 2e-5;
            grad[i][k] -= f;
            grad[i + 1][k] += f;
          }
        }
      for (int i : free) {
        Q v = grad[i] + 2 * c.reference * (q[i] - ref[i]);
        if (!v.allFinite())
          return {};
        q[i] -= c.step * v / std::max(1., v.norm());
      }
    }
  }
finish:
  double length = 0, changed = 0;
  for (int i = 0; i < n; i++) {
    double s = xy(ref[i + 1] - ref[i]).norm();
    length += s;
    if (ever.count(i) || ever.count(i + 1))
      changed += s;
  }
  trace << "stats " << stats.geo << " " << stats.gm << " " << stats.net << " "
        << stats.nm << " " << stats.fallback << " " << stats.used << " "
        << double(ever.size()) / (n - 1) << " "
        << changed / std::max(1e-12, length) << " " << !best.empty() << "\n";
  return best;
}
} // namespace swept
} // namespace isweep_planner
