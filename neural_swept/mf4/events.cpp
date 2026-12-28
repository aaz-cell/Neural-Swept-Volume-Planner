#include "search.h"
namespace four {
struct Event {
  int j, depth, mask;
  double l, h, low;
};
constexpr double safe = .09, threshold = .108;
struct Router {
  Map4 &m;
  Segment &p;
  V o;
  int j;
  double *stats, *log;
  std::vector<Event> events;
  void screen(double l, double h, int depth) {
    auto &s = *m.geo->s;
    double half = (h - l) * .5;
    V z = body(p.at(l + half), o);
    double bodyLB = z.norm() - s.radius - p.v.x() * half;
    if (bodyLB > threshold + 1e-8) {
      stats[0] += 8;
      return;
    }
    double travel = p.speed(s.radius) * half;
    if ((z - m.geo->hi).cwiseMax(m.geo->lo - z).maxCoeff() - travel >
        threshold + 1e-8) {
      stats[1] += 8;
      return;
    }
    int mask = 0;
    double low = INFINITY;
    for (int k = 0; k < 8; k++) {
      double t = s.balls[k].lower(p, o, l, h, 0, threshold, .012);
      if (t <= threshold) {
        mask |= 1 << k;
        low = std::min(low, t);
      }
    }
    if (!mask) {
      stats[2] += 8;
      return;
    }
    if (depth < 3 && travel > .027 && low + travel > -.04) {
      screen(l, l + half, depth + 1);
      screen(l + half, h, depth + 1);
      return;
    }
    stats[2] += 8 - __builtin_popcount(mask);
    stats[3] += __builtin_popcount(mask);
    if (log)
      for (int k = 0; k < 8; k++)
        if (mask & (1 << k)) {
          double *r = log + int(stats[4]++) * 7;
          r[0] = j;
          r[1] = k;
          r[2] = l;
          r[3] = h;
          r[4] = s.balls[k].lower(p, o, l, h, 0, threshold, .012);
          r[5] = depth;
          r[6] = 3;
        }
    // Do not merge across original half segments. Bound the travel of a merged
    // bracket.
    if (!events.empty() && events.back().h == l && l != .5 * p.T &&
        p.speed(s.radius) * (h - events.back().l) < .17) {
      auto &e = events.back();
      e.h = h;
      e.mask |= mask;
      e.low = std::min(e.low, low);
      e.depth = std::max(depth, e.depth);
    } else
      events.push_back({j, depth, mask, l, h, low});
  }
};
extern "C" int events4(Map4 *m, Small *net, double *cf, double T, int n,
                       double *obs, int method, double *rows, double *stats,
                       double *log) {
  Segment p(Eigen::Map<C>(cf), T);
  auto &s = *m->geo->s;
  int count = 0;
  auto tick = Clock::now();
  for (int j = 0; j < n; j++) {
    V o = Eigen::Map<V>(obs + 2 * j);
    Router r{*m, p, o, j, stats, log, {}};
    if (method == -1)
      r.events = {{j, 0, 255, 0, T / 2, -INFINITY},
                  {j, 0, 255, T / 2, T, -INFINITY}};
    else if ((o - xy(p.at(.5 * T))).norm() - s.radius - p.v.x() * T * .5 >
             threshold + 1e-8) {
      stats[0] += 8;
      continue;
    } else
      for (int h = 0; h < 2; h++)
        r.screen(T * h / 2, T * (h + 1) / 2, 0);
    if (r.events.empty())
      continue;
    if (method == -2) {
      bool front = false, back = false;
      for (auto e : r.events) {
        front |= e.l < T * .5;
        back |= e.h > T * .5;
      }
      r.events.clear();
      if (front)
        r.events.push_back({j, 0, 255, 0, T * .5, -INFINITY});
      if (back)
        r.events.push_back({j, 0, 255, T * .5, T, -INFINITY});
    }
    stats[5] += ms(tick);
    for (auto e : r.events) {
      auto t0 = Clock::now();
      Minimum a{*m, p, o, e.l, e.h};
      if (method <= 0) {
        double last = INFINITY, prev = INFINITY;
        for (int k = 0; k <= 24; k++) {
          double y = a.value(k / 24.);
          if (k >= 2 && prev >= last && last < y)
            a.brent((k - 2) / 24., k / 24., (k - 1) / 24., last);
          prev = last;
          last = y;
        }
      } else
        a.run(method, *net);
      stats[6] += a.feature;
      stats[7] += a.net;
      stats[8] += ms(t0) - a.feature - a.net;
      stats[9] += a.calls;
      stats[10] += a.steps;
      stats[11] += a.back;
      stats[12]++;
      if (a.d > .108)
        continue;
      auto tg = Clock::now();
      double t = e.l + (e.h - e.l) * a.u;
      Q pose = p.at(t);
      auto w = queryPolygonSignedDistance(s.bodyPoly, body(pose, o));
      stats[9]++;
      V g = R(pose.z()) * w.gradient;
      Q pg = poseGrad(pose, o, g);
      V witness = xy(pose) + R(pose.z()) * w.closest_point;
      int region = 0;
      double best = INFINITY;
      for (int k = 0; k < 8; k++) {
        double d = (s.balls[k].center - w.closest_point).squaredNorm();
        if (d < best) {
          best = d;
          region = k;
        }
      }
      double *row = rows + count++ * 22;
      double data[] = {double(j),
                       double(region),
                       e.l,
                       e.h,
                       e.low,
                       double(e.mask),
                       double(e.depth),
                       t,
                       a.d,
                       witness.x(),
                       witness.y(),
                       g.x(),
                       g.y(),
                       pg.x(),
                       pg.y(),
                       pg.z(),
                       double(a.calls + 1),
                       double(a.steps),
                       a.initial,
                       a.sd,
                       a.st,
                       double(a.back)};
      std::copy(data, data + 22, row);
      stats[13] += ms(tg);
    }
    tick = Clock::now();
  }
  stats[5] += ms(tick);
  return count;
}
// Independent minimum and lower bound per segment, using no regional or neural
// data.
extern "C" void gate4(Map4 *m, int ns, double *cf, double *dt, int no,
                      double *obs, double *out) {
  auto &s = *m->geo->s;
  for (int i = 0; i < ns; i++) {
    Segment p(Eigen::Map<C>(cf + 18 * i), dt[i]);
    V mid = xy(p.at(.5 * p.T));
    std::vector<std::pair<double, int>> order;
    for (int j = 0; j < no; j++)
      order.emplace_back((mid - Eigen::Map<V>(obs + 2 * j)).norm() - s.radius -
                             p.v.x() * p.T * .5 - 1e-9,
                         j);
    std::sort(order.begin(), order.end());
    double d = 1e6, lo = 1e6, t = 0;
    int id = -1, calls = 0;
    for (auto [lb, j] : order) {
      if (lb > d)
        break;
      V o = Eigen::Map<V>(obs + 2 * j);
      for (int half = 0; half < 2; half++) {
        double l = p.T * half / 2, h = l + p.T / 2;
        auto query = [&](int n) {
          return search(
              Window{Q::Zero(), Q::Zero(), l, h}, n, 32, [&](double t) {
                calls++;
                return queryPolygonSignedDistance(s.bodyPoly, body(p.at(t), o))
                    .signed_distance;
              });
        };
        auto hit = query(128);
        double err = p.speed(s.radius) * (h - l) / 256;
        if (hit.d > 0 && hit.d <= err + 1e-9) {
          hit = query(1024);
          err /= 8;
        }
        if (hit.d < d) {
          d = hit.d;
          t = hit.u;
          id = j;
        }
        lo = std::min(lo, hit.d - err - 1e-9);
      }
    }
    double row[] = {d, lo, t, double(id), double(calls)};
    std::copy(row, row + 5, out + 5 * i);
  }
}
} // namespace four
