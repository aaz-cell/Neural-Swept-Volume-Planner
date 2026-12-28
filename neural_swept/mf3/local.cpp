// Reuse MF2's exact same geometry search, independent unmodified translation
// unit.
#include "../mf2/kernel.cpp"
#include <isweep_planner/swept_distance/motion_change.h>
namespace mf3 {
using namespace mf2;
constexpr int N = 257;
struct Raster {
  std::vector<float> v;
  V center;
  Raster(const Shape &s, int k) : v(N * N), center(s.balls[k].center) {
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        V a = center + V(i - 128, j - 128) / 80;
        double d = INFINITY;
        for (auto &poly : s.cells[k])
          d = std::min(d, queryPolygonSignedDistance(poly, a).signed_distance);
        v[i * N + j] = d;
      }
  }
  double at(V x, V &g, bool &valid) const {
    V u = (x - center) * 80 + V::Constant(128);
    if (!(u.minCoeff() >= 0 && u.maxCoeff() < 256)) {
      valid = false;
      g.setZero();
      return 2.;
    }
    int a = u.x(), b = u.y();
    double f = u.x() - a, h = u.y() - b;
    auto p = &v[a * N + b];
    double cross = p[N + 1] - p[N] - p[1] + p[0];
    g = 80 * V(p[N] - p[0] + cross * h, p[1] - p[0] + cross * f);
    return p[0] + (p[N] - p[0]) * f + (p[1] - p[0]) * h + cross * h * f;
  }
};
struct Geometry {
  Shape *s;
  std::vector<Raster> ras;
  V lo, hi;
  explicit Geometry(Shape *src) : s(src), lo(src->bodyPoly[0]), hi(lo) {
    for (auto v : s->bodyPoly) {
      lo = lo.cwiseMin(v);
      hi = hi.cwiseMax(v);
    }
    for (int k = 0; k < 8; k++)
      ras.emplace_back(*s, k);
  }
};
extern "C" Geometry *prepare(Shape *s) { return new Geometry(s); }
struct Input {
  Segment p;
  double l, h;
  V o;
  int k;
  Input(double *x)
      : p(Eigen::Map<C>(x), x[18]), l(x[19]), h(x[20]), o(x[21], x[22]),
        k(x[23]) {}
};
extern "C" void teacher(Geometry *geo, int count, double *x, int steps,
                        double *y, double *features) {
  auto &s = *geo->s;
  for (int i = 0; i < count; i++, x += 24, y += 24, features += 27) {
    Input r(x);
    int k = r.k;
    auto a = query(s, k, r.p, r.o, r.l, r.h, steps);
    auto global = query(s, 8, r.p, r.o, r.l, r.h, steps);
    Q q = r.p.at(a.t);
    V z = body(q, r.o);
    PolygonSdfQuery nearest;
    nearest.signed_distance = INFINITY;
    bool vertex = false;
    for (auto &poly : s.cells[k]) {
      auto hit = queryPolygonSignedDistance(poly, z);
      if (hit.signed_distance < nearest.signed_distance)
        nearest = hit;
    }
    for (auto &poly : s.cells[k])
      for (auto v : poly)
        vertex |= (v - nearest.closest_point).norm() < 1e-6;
    auto physical =
        queryPolygonSignedDistance(s.bodyPoly, nearest.closest_point);
    V w = xy(q) + R(q.z()) * nearest.closest_point;
    y[0] = a.d;
    y[1] = (a.t - r.l) / (r.h - r.l);
    y[2] = w.x();
    y[3] = w.y();
    y[4] = a.g.x();
    y[5] = a.g.y();
    Eigen::Map<Q>(y + 6) = poseGrad(q, r.o, a.g);
    y[9] = std::abs(physical.signed_distance) < 1e-7;
    y[10] = queryPolygonSignedDistance(s.bodyPoly, z).inside;
    y[11] = a.tied;
    y[12] = vertex;
    y[13] = r.p.speed(s.radius) * (r.h - r.l) / (2 * steps);
    y[14] = global.d;
    y[15] = global.g.x();
    y[16] = global.g.y();
    y[17] = global.tied;
    y[18] = global.t;
    int last = -1, changes = 0, mins = 0;
    double prev = INFINITY, prevprev = INFINITY;
    bool valid = true;
    for (int j = 0; j <= 32; j++) {
      Q u = r.p.at(r.l + (r.h - r.l) * j / 32);
      V b = body(u, r.o);
      double best = INFINITY;
      int ix = -1;
      for (int h = 0; h < 8; h++) {
        double ds = (b - s.balls[h].center).squaredNorm();
        if (ds < best) {
          best = ds;
          ix = h;
        }
      }
      changes += last >= 0 && ix != last;
      last = ix;
      double d = INFINITY;
      for (auto &poly : s.cells[k])
        d = std::min(d, queryPolygonSignedDistance(poly, b).signed_distance);
      if (j && prevprev > prev && prev <= d)
        mins++;
      prevprev = prev;
      prev = d;
      if (j % 4 == 0) {
        V g;
        int m = j / 4;
        features[m] = geo->ras[k].at(b, g, valid);
        V gw = R(u.z()) * g;
        features[9 + 2 * m] = gw.x();
        features[10 + 2 * m] = gw.y();
      }
    }
    y[19] = changes;
    y[20] = mins + (prev < prevprev);
    y[21] = valid;
    y[22] = s.balls[k].lower(r.p, r.o, r.l, r.h, 3, .108, .012);
    y[23] = std::abs(a.d - query(s, k, r.p, r.o, r.l, r.h, steps / 2).d);
  }
}
} // namespace mf3
