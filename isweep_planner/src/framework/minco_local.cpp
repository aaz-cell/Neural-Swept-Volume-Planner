#include <isweep_planner/swept_distance/minco_local.h>
#include <isweep_planner/swept_distance/motion_change.h>
namespace isweep_planner {
namespace swept {
thread_local std::map<int, Preview> previews;
thread_local int candidate = -1;
} // namespace swept
} // namespace isweep_planner
#include <iomanip>
#include <isweep_planner/env/grid_map.h>
#include <isweep_planner/optimization/svsdf_backend/utils/minco.hpp>
#include <isweep_planner/swept_distance/shared.h>
#include <isweep_planner/swept_distance/window_screen.h>
#include <set>
#include <yaml-cpp/yaml.h>
namespace isweep_planner {
namespace swept {
namespace {
using Nodes = std::vector<Q>;
using Basis = Eigen::Matrix<double, 6, 1>;
using Coeff = Eigen::Matrix<double, 6, 3>;
struct Policy {
  std::array<double, 6> margin{};
  double maxMargin = 0;
  explicit Policy(const char *file) {
    if (!file)
      return;
    auto y = YAML::LoadFile(file);
    if (y["version"].as<std::string>() != "mf1" || !getenv("NS_MODEL") ||
        y["model"].as<std::string>() != getenv("NS_MODEL") ||
        y["margin"].size() != 6)
      throw std::runtime_error("MF policy/model mismatch");
    for (int i = 0; i < 6; i++) {
      double m = y["margin"][i].as<double>();
      if (!(m >= 0 && m <= .1))
        throw std::runtime_error("invalid MF margin");
      margin[i] = m;
      maxMargin = std::max(maxMargin, m);
    }
  }
  double error(double d, double spread) const {
    return margin[2 * (std::abs(d) < .03   ? 0
                       : std::abs(d) < .15 ? 1
                                           : 2) +
                  (spread > .005)];
  }
};
struct Params {
  YAML::Node y;
#define FIELD(k) double k = y[#k].as<double>()
  FIELD(spacing);
  FIELD(turn);
  FIELD(speed);
  FIELD(omega);
  FIELD(min_dt);
  FIELD(vmax);
  FIELD(amax);
  FIELD(wmax);
  FIELD(alphamax);
  FIELD(arc);
  FIELD(rotation);
  FIELD(seconds);
  FIELD(safe);
  FIELD(activate);
  FIELD(release);
  FIELD(screen);
  FIELD(severe);
  FIELD(step);
  FIELD(smooth);
  FIELD(reference);
  FIELD(dynamic);
  FIELD(obstacle);
  FIELD(margin);
#undef FIELD
  int guard = y["guard"].as<int>(), fine = y["fine"].as<int>(),
      refine = y["refine"].as<int>(), outer = y["outer"].as<int>(),
      inner = y["inner"].as<int>(), batch = y["batch"].as<int>();
  bool volume = y["use_volume"].as<bool>();
  explicit Params(const std::string &file) : y(YAML::LoadFile(file)) {
    for (auto &k : std::vector<std::string>{
             "spacing", "turn", "speed", "omega", "min_dt", "vmax", "amax",
             "wmax", "alphamax", "arc", "rotation", "seconds", "step", "fine",
             "inner", "outer", "batch"})
      if (!(y[k].as<double>() > 0))
        throw std::runtime_error("invalid MINCO parameter " + k);
    if (!(0 <= safe && safe <= activate && activate <= release &&
          release <= screen) ||
        guard < 0 || refine < 0)
      throw std::runtime_error("invalid MINCO gate");
  }
};
Basis basis(double t, int order = 0) {
  Basis b = Basis::Zero();
  double v = 1;
  for (int i = order; i < 6; i++) {
    b[i] = v * (order == 0 ? 1 : order == 1 ? i : i * (i - 1));
    v *= t;
  }
  return b;
}
struct Piece {
  Coeff c;
  double T;
  Q at(double t, int order = 0) const {
    return c.transpose() * basis(t, order);
  }
  Eigen::Matrix3d state(double t) const {
    Eigen::Matrix3d m;
    m << at(t), at(t, 1), at(t, 2);
    return m;
  }
  // 幂基转四次 Bernstein 速度控制点。整个分段的导数位于其凸包。
  V bounds() const {
    V bound = V::Zero();
    for (int i = 0; i <= 4; i++) {
      Q v = Q::Zero();
      double f = 1;
      for (int k = 0; k <= i; k++) {
        v += c.row(k + 1).transpose() * ((k + 1) * f);
        if (k < 4)
          f *= T * (i - k) / (4 - k);
      }
      bound = bound.cwiseMax(V(xy(v).norm(), std::abs(v.z())));
    }
    return bound;
  }
};
using Pieces = std::vector<Piece>;
Trajectory pack(const Pieces &ps) {
  Trajectory t;
  for (auto &p : ps) {
    PolyPiece x;
    YawPolyPiece a;
    x.duration = a.duration = p.T;
    x.coeffs = p.c.leftCols<2>().transpose();
    a.coeffs = p.c.col(2).transpose();
    t.pos_pieces.push_back(x);
    t.yaw_pieces.push_back(a);
  }
  return t;
}
// 固定 [lo,hi] 的左右 P/V/A，内部位置为唯一自由量。每次求解仅替换这个子区间。
struct Block {
  int lo, hi;
  minco::MINCO_S3NU solver;
  Eigen::VectorXd dt;
  Block(int a, int b, const Pieces &ps, bool initial = false)
      : lo(a), hi(b), dt(b - a) {
    Eigen::Matrix3d start = ps[a].state(0), end = ps[b - 1].state(ps[b - 1].T);
    if (initial) {
      start.rightCols<2>().setZero();
      end.rightCols<2>().setZero();
    }
    solver.setConditions(start, end, b - a);
    for (int i = a; i < b; i++)
      dt[i - a] = ps[i].T;
  }
  void fit(const Nodes &q, Pieces &ps) {
    Eigen::Matrix3Xd z(3, hi - lo - 1);
    for (int i = lo + 1; i < hi; i++)
      z.col(i - lo - 1) = q[i];
    solver.setParameters(z, dt);
    for (int i = lo; i < hi; i++)
      ps[i].c = solver.getCoeffs().middleRows<6>(6 * (i - lo));
  }
  void backward(const std::vector<Coeff> &dc, Nodes &grad, double smooth) {
    Eigen::MatrixX3d g;
    solver.getEnergyPartialGradByCoeffs(g);
    g *= smooth;
    for (int i = lo; i < hi; i++)
      g.middleRows<6>(6 * (i - lo)) += dc[i];
    Eigen::Matrix3Xd dq;
    Eigen::VectorXd dT;
    solver.propogateGrad(g, Eigen::VectorXd::Zero(hi - lo), dq, dT);
    for (int i = lo + 1; i < hi; i++)
      grad[i] += dq.col(i - lo - 1);
  }
};
Pieces seed(const Nodes &q, const Params &c) {
  int n = q.size() - 1;
  Pieces ps(n);
  for (int i = 0; i < n; i++) {
    Q d = q[i + 1] - q[i];
    auto &p = ps[i];
    p.T =
        std::max({c.min_dt, xy(d).norm() / c.speed, std::abs(d.z()) / c.omega});
    p.c.setZero();
    p.c.row(0) = q[i];
    p.c.row(1) = d / p.T;
  }
  Block global(0, n, ps, true);
  global.fit(q, ps);
  double scale = 1;
  for (auto &p : ps)
    for (int k = 0; k <= 20; k++) {
      Q v = p.at(p.T * k / 20, 1), a = p.at(p.T * k / 20, 2);
      scale = std::max({scale, xy(v).norm() / c.vmax, std::abs(v.z()) / c.wmax,
                        std::sqrt(xy(a).norm() / c.amax),
                        std::sqrt(std::abs(a.z()) / c.alphamax)});
    }
  for (auto &p : ps) {
    p.T *= scale;
    for (int k = 1; k <= 5; k++)
      p.c.row(k) /= std::pow(scale, k);
  }
  return ps;
}
struct Pair {
  int piece, id, cell;
  double l, h;
  V o;
  double lower = -INFINITY;
  double time(int j) const { return l + (h - l) * j / 4.; }
};
struct Stats {
  int geo = 0, nn = 0, fallback = 0, terms = 0, skipped = 0, batches = 0,
      inside = 0;
  double gm = 0, nm = 0;
  Answer exact(const Piece &p, const Pair &z, const Polygon &poly, int n,
               int refine) {
    auto begin = Clock::now();
    Window w{Q::Zero(), Q::Zero(), z.l, z.h};
    auto sdf = [&](double t) {
      return queryPolygonSignedDistance(poly, body(p.at(t), z.o));
    };
    auto r =
        search(w, n, refine, [&](double t) { return sdf(t).signed_distance; });
    Q q = p.at(r.u);
    auto a = sdf(r.u);
    r.closest = xy(q) + R(q.z()) * a.closest_point;
    r.go = R(q.z()) * a.gradient;
    geo++;
    gm += ms(begin);
    return r;
  }
};
Q poseGrad(Q q, V o, V g) {
  V d = o - xy(q);
  return Q(-g.x(), -g.y(), g.x() * d.y() - g.y() * d.x());
}
void dynamics(const Piece &p, Coeff &dc, const Params &c) {
  for (int j = 0; j <= 6; j++)
    for (int order : {1, 2}) {
      double t = p.T * j / 6;
      Q x = p.at(t, order);
      double m = xy(x).norm();
      double linear = order == 1 ? c.vmax : c.amax,
             angular = order == 1 ? c.wmax : c.alphamax;
      Q g = Q::Zero();
      if (m > linear)
        g.head<2>() = (1 - linear / m) * xy(x);
      if (std::abs(x.z()) > angular)
        g.z() = x.z() - std::copysign(angular, x.z());
      dc += 2 * c.dynamic / 7 * basis(t, order) * g.transpose();
    }
}
} // namespace
Trajectory localMinco(const std::string &mode, const GridMap &map,
                      const Polygon &poly, const std::vector<SE2State> &path,
                      const Gate &gate, const std::function<bool()> &expired,
                      const std::string &config) {
  const Params c(config);
  const bool neural = mode.find("neural") == 0;
  auto &view = previews[candidate];
  view = {};
  SharedMLP net;
  view.loaded = neural && net.load(getenv("NS_MODEL"), poly);
  const bool mf = view.loaded && net.top2() && getenv("NS_MF_POLICY");
  const Policy policy(mf ? getenv("NS_MF_POLICY") : nullptr);
  const bool calibrated = mf && net.shapeIndex == 2;
  const double maxMargin =
      calibrated ? std::max(c.margin, policy.maxMargin) : c.margin;
  size_t reused = 0, uncertain = 0, allocated = 0, selected = 0, corrected = 0;
  auto shape = descriptor(poly);
  double radius = 0;
  for (auto v : poly)
    radius = std::max(radius, v.norm());
  double cell = map.resolution() / std::sqrt(2.);
  Nodes q{{path[0].x, path[0].y, path[0].yaw}};
  for (size_t j = 1; j < path.size(); j++) {
    Q a = q.back(), d = Q(path[j].x, path[j].y, path[j].yaw) - a;
    d.z() = std::remainder(d.z(), 2 * M_PI);
    if (d.norm() < 1e-7)
      continue;
    int count = std::max(1, int(std::ceil(std::max(xy(d).norm() / c.spacing,
                                                   std::abs(d.z()) / c.turn))));
    for (int i = 1; i <= count; i++)
      q.push_back(a + d * (double(i) / count));
  }
  if (q.size() < 2)
    return {};
  if (q.size() == 2)
    q.insert(q.begin() + 1, ((q.front() + q.back()) * .5).eval());
  const int n = q.size() - 1;
  const Nodes ref = q;
  Pieces ps = seed(q, c);
  view.initial = pack(ps);
  std::set<int> prior, ever;
  Stats stats;
  WindowScreen screen(poly);
  size_t secondWins = 0, conflicts = 0;
  size_t regionalChecks = 0, regionalSkipped = 0;
  size_t checks = 0, featureSdf = 0;
  Trajectory best;
  double bestGap = -1e20;
  std::ofstream log;
  if (auto file = getenv("NS_TRACE"))
    log.open(file, std::ios::app);
  log << std::setprecision(15) << "candidate " << mode << " " << view.loaded
      << " " << cell << "\n";
  for (auto v : poly)
    log << "vertex " << v.transpose() << "\n";
  for (int pass = 0; pass <= c.outer && !expired(); pass++) {
    std::vector<Pair> pairs;
    std::set<int> active, free;
    std::vector<int> spanPieces;
    double start = 0, worst = 1e20, suspect = NAN;
    int id = 0;
    for (int i = 0; i < n; i++) {
      if (expired())
        goto finish;
      auto &p = ps[i];
      if (!p.c.allFinite() || !std::isfinite(p.T))
        goto finish;
      auto bound = p.bounds();
      double speed = bound.x() + radius * bound.y();
      int count =
          std::max(1, int(std::ceil(p.T * std::max({bound.x() / c.arc,
                                                    bound.y() / c.rotation,
                                                    1 / c.seconds}))));
      if (log.is_open()) {
        log << "piece " << pass << " " << i << " " << start << " " << p.T << " "
            << p.at(0).transpose() << " " << p.at(p.T).transpose() << "\n";
        log << "coeff " << pass << " " << i;
        for (int k = 0; k < 6; k++)
          log << " " << p.c.row(k);
        log << "\n";
      }
      for (int j = 0; j < count; j++, id++) {
        double l = p.T * j / count, h = p.T * (j + 1) / count;
        std::array<Q, 5> poses;
        for (int k = 0; k < 5; k++)
          poses[k] = p.at(l + (h - l) * k / 4.);
        screen.reset(poses);
        const double inflation = speed * (h - l) / 8;
        V mid = xy(poses[2]);
        double pad = radius + cell + c.screen + bound.x() * (h - l) / 2;
        auto a = map.worldToGrid(mid.x() - pad, mid.y() - pad),
             b = map.worldToGrid(mid.x() + pad, mid.y() + pad);
        double gap = 1e20, threshold = prior.count(i) ? c.release : c.activate;
        for (int x = std::max(0, a.x); x <= std::min(map.width() - 1, b.x); x++)
          for (int y = std::max(0, a.y); y <= std::min(map.height() - 1, b.y);
               y++) {
            if (!map.isRawOccupied(x, y))
              continue;
            Pair z{i, id, map.linearIndex(x, y), l, h, map.gridToWorld(x, y)};
            // 五点下界使用整段 Bernstein 速度界，只有可证明远离的点才能跳过。
            ++checks;
            // 先检查激活阈值。未命中才需要区分保护带与远点。
            double lower = screen.lowerUntil(poly, z.o, cell, inflation,
                                             threshold, c.screen);
            if (lower > threshold) {
              z.lower = lower;
              if (lower <= c.screen)
                pairs.push_back(z);
              stats.skipped++;
              continue;
            }
            pairs.push_back(z);
            auto r = stats.exact(p, z, poly, c.fine, c.refine);
            double err = speed * (h - l) / (2 * c.fine);
            if (r.d - cell <= err && r.d > cell) {
              r = stats.exact(p, z, poly, c.fine * 8, c.refine);
              err /= 8;
            }
            if (!r.valid)
              goto finish;
            double dist = r.d - cell;
            pairs.back().lower = dist - err;
            if (dist <= err && !std::isfinite(suspect))
              suspect = start + r.u;
            gap = std::min(gap, dist);
            if (dist - err < threshold)
              active.insert(i);
            if (log.is_open()) {
              V v = body(p.at(r.u), r.closest);
              int edge = 0;
              double near = 1e20;
              for (size_t e = 0; e < poly.size(); e++) {
                V d = poly[(e + 1) % poly.size()] - poly[e],
                  delta = v - poly[e];
                double m =
                    (delta -
                     d * std::max(0.,
                                  std::min(1., delta.dot(d) /
                                                   std::max(1e-16,
                                                            d.squaredNorm()))))
                        .norm();
                if (m < near) {
                  near = m;
                  edge = e;
                }
              }
              log << "hit " << pass << " " << id << " " << i << " " << edge
                  << " " << z.cell << " " << z.o.transpose() << " "
                  << r.closest.transpose() << " " << r.go.transpose() << " "
                  << r.d << " " << r.u / p.T << " " << start + r.u << " "
                  << (dist - err < threshold) << "\n";
            }
          }
        worst = std::min(worst, gap);
        if (pass == 0) {
          view.spans.push_back({start + l, start + h,
                                gap <= 0           ? 2
                                : gap < c.activate ? 1
                                                   : 0});
          spanPieces.push_back(i);
        }
        if (log.is_open())
          log << "window " << pass << " " << id << " " << i << " " << l / p.T
              << " " << h / p.T << " " << start + l << " " << start + h << " "
              << gap << " " << xy(poses[4] - poses[0]).norm() << " "
              << std::abs(poses[4].z() - poses[0].z()) << "\n";
      }
      start += p.T;
    }
    double ft = NAN;
    std::string why;
    auto tr = pack(ps);
    bool ok = gate(tr, &ft, &why);
    if (ok && std::isfinite(suspect)) {
      ok = false;
      ft = suspect;
      why = "unresolved swept cell";
    }
    log << "gate " << pass << " " << ok << " " << ft << " " << why << "\n";
    if (ok) {
      if (worst > bestGap) {
        best = tr;
        bestGap = worst;
        log << "accepted " << pass << "\n";
      }
      if (worst >= c.safe || active.empty())
        break;
    } else if (std::isfinite(ft)) {
      double t = 0;
      for (int i = 0; i < n; i++) {
        t += ps[i].T;
        if (t >= ft) {
          active.insert(i);
          break;
        }
      }
    }
    if (pass == c.outer || active.empty() ||
        (!ok && mode == "neural_hybrid" && worst < -c.severe))
      break;
    prior = active;
    int guard = c.guard + (ok ? 0 : pass);
    for (int i : active)
      for (int k = std::max(1, i - guard); k <= std::min(n - 1, i + 1 + guard);
           k++)
        free.insert(k);
    if (free.empty())
      break;
    ever.insert(free.begin(), free.end());
    for (auto k : free)
      log << "free " << pass << " " << k << "\n";
    if (pass == 0)
      for (size_t m = 0; m < spanPieces.size(); m++) {
        int i = spanPieces[m];
        if (!view.spans[m].level && (free.count(i) || free.count(i + 1)))
          view.spans[m].level = 3;
      }
    std::vector<std::unique_ptr<Block>> blocks;
    for (auto it = free.begin(); it != free.end();) {
      int a = *it, b = a;
      ++it;
      while (it != free.end() && *it == b + 1) {
        b = *it;
        ++it;
      }
      blocks.emplace_back(new Block(a - 1, b + 1, ps));
    }
    const Pieces anchor = mf ? ps : Pieces{};
    auto moving = free;
    std::vector<double> change(mf ? n : 0);
    for (int iter = 0; iter < c.inner && !expired(); iter++) {
      for (auto &b : blocks)
        b->fit(q, ps);
      if (mf)
        for (int i = 0; i < n; i++)
          change[i] =
              motionChange(ps[i].c, ps[i].T, anchor[i].c, anchor[i].T, radius);
      std::vector<Coeff> dc(n, Coeff::Zero());
      Nodes grad(n + 1, Q::Zero());
      std::vector<Feature> features;
      std::vector<const Pair *> pending;
      auto exact = [&](const Pair &z) {
        auto r = stats.exact(ps[z.piece], z, poly, c.fine, c.refine);
        double f = -2 * c.obstacle * std::max(0., c.safe + cell - r.d);
        dc[z.piece] += f * basis(r.u) *
                       poseGrad(ps[z.piece].at(r.u), z.o, r.go).transpose();
      };
      auto flush = [&]() {
        if (pending.empty())
          return;
        auto clock = Clock::now();
        auto estimates = net.batch(features, c.volume);
        stats.nm += ms(clock);
        stats.batches++;
        for (size_t k = 0; k < pending.size(); k++) {
          auto &z = *pending[k];
          auto &r = estimates[k];
          auto &f = features[k];
          if (net.top2()) {
            secondWins += r.winner == f.alternate;
            conflicts += r.disagreement;
          }
          double margin = c.margin;
          bool ambiguous = false;
          if (calibrated && r.valid) {
            margin = std::max(margin, policy.error(r.d, r.spread));
            for (double threshold : {0., cell, cell + c.safe})
              ambiguous |= r.d >= threshold && r.d - margin <= threshold;
            uncertain += ambiguous;
            corrected += margin > c.margin;
          }
          if (!r.valid || ambiguous) {
            stats.fallback++;
            exact(z);
            continue;
          }
          stats.nn++;
          bool inside = c.volume && r.d < 0;
          double d = inside ? r.volume : r.d;
          if (inside)
            stats.inside++;
          double factor =
              -2 * c.obstacle * std::max(0., c.safe + cell + margin - d);
          if (iter == 0 && log.is_open())
            log << "estimate " << pass << " " << z.id << " " << z.cell << " "
                << r.d << " " << r.volume << "\n";
          if (net.regional() && iter == 0 && log.is_open())
            log << "critical " << pass << " " << z.id << " " << z.cell << " "
                << (net.top2() ? r.winner : f.region) << " " << z.piece << " "
                << z.l + (z.h - z.l) * r.timeFraction << "\n";
          if (!factor)
            continue;
          Coeff delta = Coeff::Zero();
          for (int j = 0; j < 5; j++) {
            V g = r.gradient.segment<2>(3 * j).cast<double>() +
                  f.normal[j] * r.gradient[3 * j + 2];
            delta += factor * basis(z.time(j)) *
                     poseGrad(f.pose[j], z.o, R(f.pose[j].z()) * g).transpose();
          }
          if (delta.norm() > 1e-10)
            stats.terms++;
          dc[z.piece] += delta;
        }
        features.clear();
        pending.clear();
      };
      int prev = -1;
      std::array<Q, 5> sample;
      double inflation = 0;
      for (auto &z : pairs) {
        int i = z.piece;
        if (!free.count(i) && !free.count(i + 1))
          continue;
        if (mf && z.lower - change[i] > c.safe + maxMargin + 1e-7) {
          ++reused;
          ++stats.skipped;
          continue;
        }
        if (z.id != prev) {
          prev = z.id;
          for (int j = 0; j < 5; j++)
            sample[j] = ps[i].at(z.time(j));
          if (!view.loaded)
            screen.reset(sample);
          V bound = ps[i].bounds();
          inflation = (bound.x() + radius * bound.y()) * (z.h - z.l) / 8;
        }
        if (!view.loaded) {
          ++checks;
          double limit = c.safe + cell + c.margin;
          if (screen.lowerUntil(poly, z.o, 0., inflation, limit, limit) >
              limit) {
            stats.skipped++;
            continue;
          }
          if (neural)
            stats.fallback++;
          exact(z);
          continue;
        }
        Feature f;
        if (!net.direct())
          featureSdf += 5;
        f.encode(poly, z.o, sample, shape, net.direct());
        if (net.regional()) {
          ++regionalChecks;
          f.region = net.route(f, c.safe + cell + maxMargin + inflation + 1e-5,
                               &f.alternate);
          if (f.region < 0) {
            ++regionalSkipped;
            ++stats.skipped;
            continue;
          }
        }
        if (!net.direct() && f.base - inflation > c.safe + cell + c.margin) {
          stats.skipped++;
          continue;
        }
        features.push_back(f);
        pending.push_back(&z);
        if (int(features.size()) * (net.top2() ? 2 : 1) >= c.batch)
          flush();
      }
      flush();
      if (mf && iter == 0 && pass == 0) {
        Nodes event(n + 1, Q::Zero());
        for (auto &b : blocks) {
          b->backward(dc, event, 0.);
          std::vector<std::pair<double, int>> scores;
          double total = 0;
          for (int j = b->lo + 1; j < b->hi; j++) {
            double e = event[j].squaredNorm();
            scores.emplace_back(e, j);
            total += e;
          }
          if (!(total > 1e-14) || !std::isfinite(total))
            continue;
          std::sort(scores.rbegin(), scores.rend());
          double kept = 0;
          for (auto &score : scores) {
            if (kept >= .95 * total)
              moving.erase(score.second);
            kept += score.first;
          }
        }
      }
      allocated += free.size();
      selected += moving.size();
      for (auto &b : blocks) {
        for (int i = b->lo; i < b->hi; i++)
          dynamics(ps[i], dc[i], c);
        b->backward(dc, grad, c.smooth);
      }
      for (auto i : moving) {
        Q v = grad[i] + 2 * c.reference * (q[i] - ref[i]);
        if (!v.allFinite())
          goto finish;
        q[i] -= c.step * v / std::max(1., v.norm());
      }
    }
    for (auto &b : blocks)
      b->fit(q, ps);
  }
finish:
  view.queries = stats.nn;
  view.terms = stats.terms;
  view.strict = best.empty() && mode != "neural_selective";
  double length = 0, changed = 0;
  for (int i = 0; i < n; i++) {
    double s = xy(ref[i + 1] - ref[i]).norm();
    length += s;
    if (ever.count(i) || ever.count(i + 1))
      changed += s;
  }
  if (view.loaded)
    log << "feature_sdf " << featureSdf << " " << net.direct() << "\n";
  if (mf)
    log << "mf1 " << reused << " " << uncertain << " " << allocated << " "
        << selected << " " << corrected << " " << calibrated << "\n";
  if (view.loaded && net.regional())
    log << "regional " << regionalChecks << " " << regionalSkipped << "\n";
  if (view.loaded && net.top2())
    log << "top2 " << 2 * (stats.nn + stats.fallback) << " " << secondWins
        << " " << conflicts << "\n";
  log << "screen " << checks << " " << screen.evaluations << " "
      << screen.excluded << "\n";
  log << "batch " << stats.batches << " " << stats.skipped << " "
      << stats.inside << "\n";
  log << "stats " << stats.geo << " " << stats.gm << " " << stats.nn << " "
      << stats.nm << " " << stats.fallback << " " << stats.terms << " "
      << double(ever.size()) / (n - 1) << " "
      << changed / std::max(1e-12, length) << " " << !best.empty() << "\n";
  return best;
}
} // namespace swept
} // namespace isweep_planner
