#include "infer.cpp"
namespace mf3 {
using Grad = Eigen::Matrix<double, 6, 1>;
struct Edge {
  V a, v;
  int id;
};
struct World {
  Geometry *geo;
  std::array<std::vector<Edge>, 8> outer;
  std::array<Segment, 3> *anchor = nullptr;
  std::vector<double> cache;
  std::vector<V> obstacles;
  World(Geometry *g) : geo(g) {
    const Polygon &p = g->s->bodyPoly;
    for (int k = 0; k < 8; k++)
      for (auto &cell : g->s->cells[k])
        for (int j = 0; j < int(cell.size()); j++) {
          V a = cell[j], v = cell[(j + 1) % cell.size()] - a;
          if (v.norm() < 1e-10)
            continue;
          for (int e = 0; e < int(p.size()); e++) {
            V dir = p[(e + 1) % p.size()] - p[e];
            auto on = [&](V u) {
              return (u - p[e] -
                      dir * std::clamp((u - p[e]).dot(dir) / dir.squaredNorm(),
                                       0., 1.))
                         .norm() < 1e-7;
            };
            if (on(a) && on(a + v)) {
              outer[k].push_back({a, v, e});
              break;
            }
          }
        }
  }
  ~World() { delete anchor; }
};
extern "C" World *createWorld(Geometry *geo) { return new World(geo); }
extern "C" void destroyWorld(World *w) { delete w; }
struct Hit {
  double d = INFINITY, t = 0;
  V g = V::Zero(), w = V::Zero();
  int edge = -1;
};
Hit boundary(World &w, int k, Q pose, V o) {
  V z = body(pose, o);
  Hit best;
  for (auto &e : w.outer[k]) {
    V a =
        e.a + e.v * std::clamp((z - e.a).dot(e.v) / e.v.squaredNorm(), 0., 1.);
    double d = (z - a).norm();
    if (d < best.d) {
      best.d = d;
      best.w = xy(pose) + R(pose.z()) * a;
      best.edge = e.id;
      best.g = (o - best.w) / std::max(d, 1e-12);
    }
  }
  return best;
}
struct Item {
  int i, j, k;
  double l, h, lb;
  V o;
  int row = -1;
  Contact wholeHit;
};
enum Count {
  coarse,
  cacheHit,
  lowerPrune,
  candidates,
  netRows,
  batches,
  exact,
  hard,
  soft,
  abnormal,
  domain,
  artificial,
  whole,
  lowerMs,
  featuresMs,
  forwardMs,
  reverseMs,
  geometryMs,
  fallbackMs,
  assembleMs,
  seeded,
  cacheMs,
  globalCalls,
  gridRows
};
int originalEdge(const Polygon &p, V z) {
  int id = -1;
  double best = 1e-6;
  for (int e = 0; e < int(p.size()); e++) {
    V dir = p[(e + 1) % p.size()] - p[e];
    double d =
        (z - p[e] -
         dir * std::clamp((z - p[e]).dot(dir) / dir.squaredNorm(), 0., 1.))
            .norm();
    if (d < best) {
      id = e;
      best = d;
    }
  }
  return id;
}
// Three-piece local block, two windows per piece. Each row is a separate
// constraint.
extern "C" int contacts(World *w, Model *m, double *coeff, double *dt,
                        double *sens, int no, double *obs, double *option,
                        double *margin, double *out, double *stats) {
  auto tic = Clock::now();
  auto &geo = *w->geo;
  auto &s = *geo.s;
  int mode = option[0]; // 0 geometry, 1 neural, 2 cost-aware hybrid, 3 grid
  bool physical = option[1], useCache = option[2], all = option[3],
       seed = option[4];
  int steps = 24;
  constexpr double threshold = .108;
  std::array<Segment, 3> ps = {Segment(Eigen::Map<C>(coeff), dt[0]),
                               Segment(Eigen::Map<C>(coeff + 18), dt[1]),
                               Segment(Eigen::Map<C>(coeff + 36), dt[2])};
  std::array<double, 3> change{};
  if (useCache && w->anchor) {
    bool reset = w->obstacles.size() != size_t(no);
    for (int i = 0; i < 3; i++)
      reset |= dt[i] != (*w->anchor)[i].T;
    for (int j = 0; !reset && j < no; j++)
      reset = !(w->obstacles[j].array() == Eigen::Map<V>(obs + 2 * j).array())
                   .all();
    if (reset) {
      delete w->anchor;
      w->anchor = nullptr;
    }
  }
  bool first = useCache && !w->anchor;
  if (first) {
    w->anchor = new std::array<Segment, 3>(ps);
    w->cache.assign(no * 48, -INFINITY);
    w->obstacles.clear();
    for (int j = 0; j < no; j++)
      w->obstacles.push_back(Eigen::Map<V>(obs + 2 * j));
  }
  if (useCache && !first)
    for (int i = 0; i < 3; i++)
      change[i] =
          motionChange(ps[i].c, dt[i], (*w->anchor)[i].c, dt[i], s.radius) +
          1e-8;
  stats[cacheMs] = ms(tic);
  tic = Clock::now();
  static thread_local std::vector<Item> items;
  items.clear();
  items.reserve(no * 48);
  for (int i = 0; i < 3; i++)
    for (int half = 0; half < 2; half++) {
      auto &p = ps[i];
      double l = half * dt[i] * .5, h = l + dt[i] * .5;
      Q mid = p.at(.5 * (l + h));
      for (int j = 0; j < no; j++) {
        V o = Eigen::Map<V>(obs + 2 * j), b = body(mid, o);
        double circle = b.norm() - s.radius - p.v.x() * (h - l) * .5;
        double box = (b - geo.hi).cwiseMax(geo.lo - b).maxCoeff() -
                     p.speed(s.radius) * (h - l) * .5;
        if (!all && std::max(circle, box) > threshold + 1e-8) {
          stats[coarse] += 8;
          continue;
        }
        int offset = ((i * 2 + half) * no + j) * 8;
        bool possible = false;
        auto begin = items.size();
        for (int k = 0; k < 8; k++) {
          double old = useCache ? w->cache[offset + k] - change[i] : -INFINITY;
          if (!all && old > threshold) {
            stats[cacheHit]++;
            continue;
          }
          double lb =
              std::max(old, s.balls[k].lower(p, o, l, h, 3, threshold, .012));
          if (first)
            w->cache[offset + k] = lb;
          if (!all && lb > threshold) {
            stats[lowerPrune]++;
            continue;
          }
          possible |= lb <= 0;
          items.push_back({i, j, k, l, h, lb, o});
        }
        // A negative whole-body minimum is represented once, never once per cut
        // cell.
        if (physical && possible) {
          auto start = Clock::now();
          auto a = query(s, 8, p, o, l, h, steps);
          double err = p.speed(s.radius) * (h - l) / (2 * steps);
          stats[globalCalls]++;
          stats[exact]++;
          if (a.d <= err && a.d > 0) {
            a = query(s, 8, p, o, l, h, 192);
            stats[globalCalls]++;
            stats[exact]++;
            err /= 8;
          }
          stats[geometryMs] += ms(start);
          if (a.d <= err) {
            items.resize(begin);
            items.push_back({i, j, -1, l, h, -INFINITY, o});
            items.back().wholeHit = a;
            stats[whole]++;
          }
        }
      }
    }
  stats[lowerMs] = ms(tic) - stats[geometryMs];
  stats[candidates] = items.size();
  tic = Clock::now();
  int n = 0;
  tmp.resize(items.size());
  for (auto &item : items) {
    int k = item.k;
    if (k < 0 || !mode)
      continue;
    if (mode == 2 && items.size() < 5 && s.bodyPoly.size() <= 16)
      continue;
    item.row = n;
    auto &row = tmp[n++];
    row.base = INFINITY;
    row.valid = true;
    for (int j = 0; j < 9; j++) {
      auto q = ps[item.i].at(item.l + (item.h - item.l) * j / 8);
      V g;
      row.samples[j] = geo.ras[k].at(body(q, item.o), g, row.valid);
      row.grads[j] = R(q.z()) * g;
      if (row.samples[j] < row.base) {
        row.base = row.samples[j];
        row.index = j;
      }
    }
  }
  if (n && mode != 3) {
    m->x.resize(9, n);
    for (int i = 0; i < n; i++)
      tmp[i].feed(*m, i);
    stats[featuresMs] = ms(tic);
    tic = Clock::now();
    m->forward();
    stats[forwardMs] = ms(tic);
    tic = Clock::now();
    m->backward();
    stats[reverseMs] = ms(tic);
    stats[batches]++;
    stats[netRows] = n;
  } else {
    stats[featuresMs] = ms(tic);
    stats[gridRows] = n;
  }
  tic = Clock::now();
  int count = 0;
  double priorMs = stats[geometryMs];
  for (auto &item : items) {
    int k = item.k, i = item.i, j = item.j;
    auto &p = ps[i];
    double l = item.l, h = item.h;
    auto o = item.o;
    int offset = ((i * 2 + int(l > 0)) * no + j) * 8 + k;
    Hit a;
    int reason = -1;
    double pred[24] = {}, error = 0;
    bool use = item.row >= 0;
    if (use) {
      tmp[item.row].read(*m, item.row, pred, mode == 3);
      a.d = pred[0];
      a.t = l + (h - l) * pred[1];
      a.g = V(pred[4], pred[5]);
      error = mode == 3
                  ? .018
                  : margin[(std::abs(a.d) >= .12 ? 2 : 0) + (pred[2] > .002)];
      if (!pred[3] || !std::isfinite(a.d) || !std::isfinite(error) ||
          p.speed(s.radius) * (h - l) > 2.)
        reason = domain;
      else if (!a.g.allFinite() || a.g.norm() < .65 || a.g.norm() > 1.45 ||
               a.d < item.lb - 1e-7)
        reason = abnormal;
      else if (a.d <= error)
        reason = hard;
      else if (pred[2] > .006 ||
               ((a.d - error <= .09) && a.d > .09 && error > .015))
        reason = soft;
      else if (physical) {
        auto z = boundary(*w, k, p.at(a.t), o);
        if (z.edge < 0 || std::abs(z.d - a.d) > .008 || z.g.dot(a.g) < .88)
          reason = artificial;
        else {
          a.w = z.w;
          a.edge = z.edge;
        }
      }
      if (reason >= 0) {
        stats[reason]++;
        use = false;
      } else if (!physical)
        a.w = o - a.d * a.g;
    }
    if (!use) {
      auto start = Clock::now();
      if (physical && k >= 0) {
        if (w->outer[k].empty())
          continue;
        auto r =
            search(Window{Q::Zero(), Q::Zero(), l, h}, steps, 32,
                   [&](double t) { return boundary(*w, k, p.at(t), o).d; });
        a = boundary(*w, k, p.at(r.u), o);
        a.t = r.u;
      } else {
        auto r = k < 0 ? item.wholeHit : query(s, k, p, o, l, h, steps);

        if (seed && item.row >= 0 && std::isfinite(pred[1])) {
          // Extra local trial only; leave all coarse extrema and endpoints
          // intact.
          double t = l + (h - l) * pred[1], pad = (h - l) / steps;
          auto trial =
              query(s, k, p, o, std::max(l, t - pad), std::min(h, t + pad), 4);
          if (trial.d < r.d)
            r = trial;
          stats[seeded]++;
          stats[exact]++;
        }
        a.d = r.d;
        a.t = r.t;
        a.g = r.g;
        Q q = p.at(r.t);
        auto x = body(q, o);
        PolygonSdfQuery hit;
        hit.signed_distance = INFINITY;
        if (k < 0)
          hit = queryPolygonSignedDistance(s.bodyPoly, x);
        else
          for (auto &poly : s.cells[k]) {
            auto b = queryPolygonSignedDistance(poly, x);
            if (b.signed_distance < hit.signed_distance)
              hit = b;
          }
        a.w = xy(q) + R(q.z()) * hit.closest_point;
        a.edge = originalEdge(s.bodyPoly, hit.closest_point);
        if (first && k >= 0)
          w->cache[offset] =
              std::max(w->cache[offset],
                       a.d - p.speed(s.radius) * (h - l) / (2 * steps) - 1e-8);
      }
      if (k >= 0)
        stats[exact]++;
      stats[reason >= 0 ? fallbackMs : geometryMs] += ms(start);
    }
    if (a.d >= .09)
      continue;
    Grad grad = Grad::Zero();
    Q pg = Q::Zero();
    Eigen::Map<Eigen::Matrix<double, 6, 2, Eigen::RowMajor>> J(sens + 12 * i);
    auto add = [&](double t, V g) {
      auto phi = (J.transpose() * basis(t)).eval();
      Q v = poseGrad(p.at(t), o, g);
      pg += v;
      for (int z = 0; z < 2; z++)
        grad.segment<3>(3 * z) += phi[z] * v;
    };
    if (use)
      for (int z = 0; z < 9; z++)
        add(l + (h - l) * z / 8, Eigen::Map<V>(pred + 6 + 2 * z));
    else
      add(a.t, a.g);
    double *r = out + count++ * 24;
    r[0] = a.d;
    r[1] = a.t + (i > 0 ? dt[0] : 0) + (i > 1 ? dt[1] : 0);
    r[2] = j;
    r[3] = k;
    r[4] = a.edge;
    r[5] = a.w.x();
    r[6] = a.w.y();
    r[7] = a.g.x();
    r[8] = a.g.y();
    Eigen::Map<Grad>(r + 9) = grad;
    Eigen::Map<Q>(r + 15) = pg;
    r[18] = i * 2 + (l > 0);
    r[19] = use;
    r[20] = reason;
    r[21] = item.lb;
    r[22] = pred[0];
    r[23] = k < 0 ? 1. : s.weight[k];
  }
  stats[assembleMs] =
      std::max(0., ms(tic) + priorMs - stats[geometryMs] - stats[fallbackMs]);
  return count;
}
} // namespace mf3
