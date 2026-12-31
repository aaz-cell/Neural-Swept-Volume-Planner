// Closed footprint versus full closed cells, cylinders, point obstacles and map
// sides. All angles are unwrapped. No fast-math. The broad phase never
// certifies by samples.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <limits>
#include <cstdint>
#include <utility>
#include <queue>
#include <chrono>
namespace mf11 {
struct V {
  double x = 0, y = 0;
  V operator+(V v) const { return {x + v.x, y + v.y}; }
  V operator-(V v) const { return {x - v.x, y - v.y}; }
  V operator*(double k) const { return {x * k, y * k}; }
  V left() const { return {-y, x}; }
  double dot(V v) const { return x * v.x + y * v.y; }
  double sq() const { return dot(*this); }
  double norm() const { return std::sqrt(sq()); }
};
V low(V a, V b) { return {std::min(a.x, b.x), std::min(a.y, b.y)}; }
V high(V a, V b) { return {std::max(a.x, b.x), std::max(a.y, b.y)}; }
struct Rot {
  double c, s;
  Rot(double a) : c(std::cos(a)), s(std::sin(a)) {}
  V operator()(V v) const { return {c * v.x - s * v.y, s * v.x + c * v.y}; }
};
struct Pose {
  V p;
  double a;
  Pose operator+(Pose b) const { return {p + b.p, a + b.a}; }
  Pose operator*(double h) const { return {p * h, a * h}; }
  bool valid() const {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(a);
  }
};
struct Hit {
  double d = 1e30, id = -10;
  V n, b, o;
  double yaw = 0, t = 0, l = 0, h = 0, part = -1;
};
static_assert(sizeof(Pose) == 3 * sizeof(double) &&
              sizeof(Hit) == 13 * sizeof(double));
struct Box {
  V a, b;
  V nearest(V x) const { return high(a, low(b, x)); }
  bool inside(V x) const {
    return x.x >= a.x && x.x <= b.x && x.y >= a.y && x.y <= b.y;
  }
  bool crosses(V u, V v) const {
    V d = v - u;
    double l = 0, h = 1;
    auto slab = [&](double p, double q, double i, double j) {
      if (q == 0)
        return p >= i && p <= j;
      double s = (i - p) / q, t = (j - p) / q;
      l = std::max(l, std::min(s, t));
      h = std::min(h, std::max(s, t));
      return l <= h + 1e-13;
    };
    return slab(u.x, d.x, a.x, b.x) && slab(u.y, d.y, a.y, b.y);
  }
};
struct Poly {
  std::vector<V> v;
  bool ccw;
  V lo, hi;
  explicit Poly(int n) : v(n), ccw(true) {}
  void reset(const std::vector<V> &body, Pose p) {
    Rot r(p.a);
    lo = {1e100, 1e100};
    hi = {-1e100, -1e100};
    for (size_t i = 0; i < v.size(); ++i) {
      v[i] = p.p + r(body[i]);
      lo = low(lo, v[i]);
      hi = high(hi, v[i]);
    }
  }
  bool contains(V p) const {
    bool inside = false;
    V u = v.back();
    for (V x : v) {
      if ((x.y > p.y) != (u.y > p.y) &&
          p.x < (u.x - x.x) * (p.y - x.y) / (u.y - x.y) + x.x)
        inside = !inside;
      u = x;
    }
    return inside;
  }
  Hit disc(V p, double r) const {
    double best = 1e100;
    V u = v.back(), nearest{}, side{};
    bool inside = false;
    for (V x : v) {
      V w = x - u;
      if ((x.y > p.y) != (u.y > p.y) &&
          p.x < (u.x - x.x) * (p.y - x.y) / (u.y - x.y) + x.x)
        inside = !inside;
      double norm = w.sq();
      if (norm > 0) {
        V q = u + w * std::clamp((p - u).dot(w) / norm, 0., 1.);
        double d = (q - p).sq();
        if (d < best) {
          best = d;
          nearest = q;
          side = w;
        }
      }
      u = x;
    }
    double s = std::sqrt(best);
    V n = s > 1e-13 ? (nearest - p) * ((inside ? -1. : 1.) / s)
                    : side.left() * ((ccw ? 1. : -1.) / side.norm());
    return {(inside ? -s : s) - r, 0, n, nearest, p + n * r};
  }
  // For overlap choose the cheapest separating translation among tested axes.
  // For concave bodies this is a feasible escape certificate, not exact
  // penetration.
  Hit escape(Box box) const {
    double best = 1e100;
    Hit ans;
    bool rotates = false, from_body = false;
    auto axis = [&](V n) {
      double upper = -1e100, lower = 1e100;
      V a{}, b{};
      for (V p : v) {
        double s = p.dot(n);
        if (s > upper) {
          upper = s;
          b = p;
        }
        if (s < lower) {
          lower = s;
          a = p;
        }
      }
      V m = box.a, M = box.b;
      if (n.x < 0)
        std::swap(m.x, M.x);
      if (n.y < 0)
        std::swap(m.y, M.y);
      double l = M.dot(n) - lower, h = upper - m.dot(n);
      if (l < best) {
        rotates = from_body;
        best = l;
        ans = {-l, 0, n, a, M};
      }
      if (h < best) {
        rotates = from_body;
        best = h;
        ans = {-h, 0, n * (-1), b, m};
      }
    };
    axis({1, 0});
    axis({0, 1});
    from_body = true;
    V u = v.back();
    for (V q : v) {
      V d = q - u;
      if (d.sq() > 1e-24)
        axis(d.left() * (1. / d.norm()));
      u = q;
    }
    ans.d = std::min(0., ans.d);
    // Align the obstacle point to the translated supporting face when possible.
    if (rotates)
      ans.b = ans.o + ans.n * ans.d;
    else
      ans.o = box.nearest(ans.b - ans.n * ans.d);
    return ans;
  }
  Hit rect(Box a) const {
    bool possible =
        hi.x >= a.a.x && lo.x <= a.b.x && hi.y >= a.a.y && lo.y <= a.b.y;
    double best = 1e100;
    V b{}, o{}, u = v.back();
    const V corners[4] = {a.a, a.b, {a.a.x, a.b.y}, {a.b.x, a.a.y}};
    for (V q : v) {
      if (possible && (a.inside(q) || a.crosses(u, q)))
        return escape(a);
      V e = a.nearest(q);
      double d = (q - e).sq();
      if (d < best) {
        best = d;
        b = q;
        o = e;
      }
      V w = q - u;
      if (w.sq() > 0)
        for (V p : corners) {
          double z = (p - u).dot(w);
          if (z <= 0 || z >= w.sq())
            continue;
          V pt = u + w * (z / w.sq());
          double ds = (pt - p).sq();
          if (ds < best) {
            best = ds;
            b = pt;
            o = p;
          }
        }
      u = q;
    }
    if ((possible && contains(a.a)) || best < 1e-26)
      return escape(a);
    double d = std::sqrt(best);
    return {d, 0, (b - o) * (1. / d), b, o};
  }
  Hit wall(int side, V sz) const {
    V n = {};
    (side < 2 ? n.x : n.y) = (side % 2 == 0 ? 1. : -1.);
    double dist = 1e100;
    V p{};
    for (V x : v)
      if (x.dot(n) < dist) {
        dist = x.dot(n);
        p = x;
      }
    if (side % 2)
      dist += side == 1 ? sz.x : sz.y;
    return {dist, double(-side - 1), n, p, p - n * dist};
  }
};
struct Counter {
  int64_t poses = 0, pairs = 0, segments = 0, splits = 0, depth = 0;
};
struct Scene {
  std::vector<V> body;
  Pose origin;
  Rot toLocal, toWorld;
  double r, radius = 0;
  int rows, cols, discs;
  const unsigned char *grid;
  const double *dots;
  int n;
  Poly poly;
  Counter count;
  bool prune = false;
  Scene(const V *b, int nb, Pose o, double res, int h, int w, int disc,
        const unsigned char *occ, const double *obstacles, int m)
      : body(b, b + nb), origin(o), toLocal(-o.a), toWorld(o.a), r(res),
        rows(h), cols(w), discs(disc), grid(occ), dots(obstacles), n(m),
        poly(nb) {
    double area = 0;
    V u = body.back();
    for (V p : body) {
      radius = std::max(radius, p.norm());
      area += u.left().dot(p);
      u = p;
    }
    poly.ccw = area > 0;
  }
  // Fill the k nearest *different* solids within cap. A missing hit certifies
  // d>=cap.
  void query(Pose pose, double cap, Hit *out, int k, int only = -999999) {
    ++count.poses;
    for (int i = 0; i < k; i++) {
      out[i] = Hit{};
      out[i].d = cap;
    }
    if (!pose.valid() || !std::isfinite(cap) || cap <= 0) {
      out[0].d = -1e100;
      return;
    }
    Pose p = {toLocal(pose.p - origin.p), pose.a - origin.a};
    poly.reset(body, p);
    auto add = [&](Hit h, int id) {
      if (h.d >= out[k - 1].d)
        return;
      h.id = id;
      h.yaw = h.n.dot((h.b - p.p).left());
      h.n = toWorld(h.n);
      h.b = origin.p + toWorld(h.b);
      h.o = origin.p + toWorld(h.o);
      int j = k - 1;
      while (j > 0 && h.d < out[j - 1].d) {
        out[j] = out[j - 1];
        --j;
      }
      out[j] = h;
    };
    if (rows > 0) {
      double sides[4] = {poly.lo.x, cols * r - poly.hi.x, poly.lo.y,
                         rows * r - poly.hi.y};
      for (int j = 0; j < 4; ++j)
        if ((only == -999999 || only == -j - 1) && (!prune || sides[j] < cap)) {
          add(poly.wall(j, {cols * r, rows * r}), -j - 1);
          ++count.pairs;
        }
      auto index = [&](double x, int size) {
        return int(std::clamp(std::floor(x / r), 0., double(size)));
      };
      int y0 = index(poly.lo.y - cap - 1e-10, rows),
          y1 = index(poly.hi.y + cap + 1e-10, rows);
      int x0 = index(poly.lo.x - cap - 1e-10, cols),
          x1 = index(poly.hi.x + cap + 1e-10, cols);
      if (only != -999999) {
        if (only < 0 || only >= rows * cols)
          return;
        y0 = y1 = only / cols;
        x0 = x1 = only % cols;
      }
      for (int i = y0; i <= y1 && i < rows; ++i)
        for (int j = x0; j <= x1 && j < cols; ++j) {
          int id = i * cols + j;
          if (!grid[id])
            continue;
          V a{j * r, i * r};
          V b{a.x + r, a.y + r};
          double lim = std::max(0., out[k - 1].d);
          if (poly.lo.x > b.x + lim || poly.lo.y > b.y + lim ||
              poly.hi.x < a.x - lim || poly.hi.y < a.y - lim)
            continue;
          ++count.pairs;
          add(discs ? poly.disc((a + b) * .5, r * .5) : poly.rect({a, b}), id);
        }
    } else {
      for (int i = 0; i < n; i++) {
        if (only != -999999 && only != i)
          continue;
        V center{dots[3 * i], dots[3 * i + 1]};
        double rad = dots[3 * i + 2], lim = std::max(0., out[k - 1].d) + rad;
        if (poly.lo.x > center.x + lim || poly.lo.y > center.y + lim ||
            poly.hi.x < center.x - lim || poly.hi.y < center.y - lim)
          continue;
        ++count.pairs;
        add(poly.disc(center, rad), i);
      }
    }
  }
};
using Curve = std::array<Pose, 6>;
static Pose at(const Curve &c, double s) {
  Pose x = c[5];
  for (int i = 4; i >= 0; --i)
    x = c[i] + x * s;
  return x;
}
static Pose split(const Curve &b, Curve &l, Curve &h) {
  Curve t = b;
  l[0] = b[0];
  h[5] = b[5];
  for (int j = 1; j <= 5; ++j) {
    for (int i = 0; i < 6 - j; ++i)
      t[i] = (t[i] + t[i + 1]) * .5;
    l[j] = t[0];
    h[5 - j] = t[5 - j];
  }
  return t[0];
}
constexpr double safe = .09;
struct Proof {
  Scene &scene;
  double lower = 1e100, upper = 1e100;
  int depth, calls = 0;
  Hit witness{};
  int verify(const Curve &b, int idx, double l, double h, int d) {
    Curve a, c;
    Pose center = split(b, a, c);
    if (!center.valid())
      return -2;
    double e = 0;
    for (const auto &v : b)
      e = std::max(e, (v.p - center.p).norm() +
                          scene.radius * std::abs(v.a - center.a));
    double need = safe + e + 1e-8;
    Hit z;
    scene.query(center, need + 1e-7, &z, 1);
    ++calls;
    scene.count.depth = std::max(scene.count.depth, int64_t(d));
    if (z.id != -10)
      upper = std::min(upper, z.d);
    if (z.d >= need) {
      lower = std::min(lower, z.d - e - 1e-8);
      return 1;
    }
    z.t = (l + h) * .5;
    z.l = l;
    z.h = h;
    z.part = idx;
    if (z.d < safe) {
      witness = z;
      return 0;
    }
    if (d >= depth || calls > 30000) {
      witness = z;
      return -1;
    }
    ++scene.count.splits;
    int s = verify(a, idx, l, z.t, d + 1);
    return s == 1 ? verify(c, idx, z.t, h, d + 1) : s;
  }
};
} // namespace mf11
using namespace mf11;
extern "C" {
Scene *create11(const V *b, int n, const Pose *p, double r, int h, int w,
                int disc, const unsigned char *a, const double *o, int m) {
  return new Scene(b, n, *p, r, h, w, disc, a, o, m);
}
void free11(Scene *s) { delete s; }
void reset11(Scene *s) { s->count = {}; }
void stats11(Scene *s, Counter *c) { *c = s->count; }
void distance11(Scene *s, const Pose *p, int n, double cap, Hit *out, int k,
                int only) {
  for (int i = 0; i < n; ++i)
    s->query(p[i], cap, out + i * k, k, only);
}
int verify11(Scene *s, const Curve *ctrl, const double *t, int n, int depth,
             Hit *w, double *stats, int *all) {
  Proof proof{*s, 1e100, 1e100, depth};
  int status = 1;
  for (int i = 0; i < n; i++) {
    ++s->count.segments;
    int code = proof.verify(ctrl[i], i, 0, t[i], 0);
    if (all)
      all[i] = code;
    if (code != 1) {
      if (status == 1 || code < status) {
        *w = proof.witness;
        status = code;
      }
      if (!all)
        break;
    }
  }
  stats[0] = status == 1 ? proof.lower : -1e100;
  stats[1] = proof.upper;
  stats[2] = proof.calls;
  return status;
}
}
extern "C" int scan11(Scene *s, const Curve *c, const double *t, int n,
                      double cap, int bins, int k, int refine, double merge,
                      Hit *hits, int maxhits) {
  std::vector<Hit> samples;
  samples.reserve((bins + 1) * n * k);
  std::vector<Hit> tmp(k);
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= bins; ++j) {
      if (i > 0 && j == 0)
        continue;
      double u = t[i] * double(j) / bins;
      s->query(at(c[i], u), cap, tmp.data(), k);
      for (auto h : tmp)
        if (h.id != -10) {
          h.t = u;
          h.part = i;
          h.l = std::max(0., u - t[i] / bins);
          h.h = std::min(t[i], u + t[i] / bins);
          samples.push_back(h);
        }
    }
  std::stable_sort(samples.begin(), samples.end(),
                   [](const Hit &a, const Hit &b) { return a.d < b.d; });
  auto redundant = [&](const Hit &h, int m) {
    double x = h.part + h.t / t[int(h.part)];
    for (int j = 0; j < m; ++j) {
      const Hit &z = hits[j];
      double u = z.part + z.t / t[int(z.part)];
      if (std::abs(x - u) <= merge && z.n.dot(h.n) > .96 &&
          std::abs(z.yaw - h.yaw) < .22 * s->radius)
        return true;
    }
    return false;
  };
  int m = 0;
  for (auto h : samples) {
    if (redundant(h, m))
      continue;
    int i = int(h.part);
    double step = t[i] / bins;
    for (int j = 0; j < refine; ++j) {
      step *= .5;
      double center = h.t;
      for (double u : {center - step, center + step}) {
        if (u < 0 || u > t[i])
          continue;
        Hit z;
        s->query(at(c[i], u), cap, &z, 1, int(h.id));
        if (z.d < h.d) {
          z.part = i;
          z.t = u;
          z.l = h.l;
          z.h = h.h;
          h = z;
        }
      }
    }
    if (!redundant(h, m))
      hits[m++] = h;
    if (m == maxhits)
      break;
  }
  return m;
}
// Coordinate ascent on the box-constrained soft-margin dual. The derivative
// along coordinate i has Lipschitz bound ||G_i||^2 + 1/rho. No dense Gram.
extern "C" int qp11(const double *G, const double *b, const double *r,
                    const double *prior, int m, int n, double reg, int sweeps,
                    double *z, double *lambda) {
  std::vector<double> y(prior, prior + n), step(m);
  for (int i = 0; i < m; ++i) {
    const double *g = G + i * n;
    double a = reg;
    for (int j = 0; j < n; ++j)
      a += g[j] * g[j];
    step[i] = 1. / a;
    lambda[i] = 0;
  }
  for (int j = 0; j < n; ++j)
    z[j] = std::clamp(y[j], -r[j], r[j]);
  for (int it = 0; it < sweeps; ++it) {
    double maxerr = 0;
    for (int k = 0; k < m; ++k) {
      int i = it % 2 == 0 ? k : m - 1 - k;
      const double *g = G + i * n;
      double e = b[i] - reg * lambda[i];
      for (int j = 0; j < n; ++j)
        e -= g[j] * z[j];
      double d = std::max(-lambda[i], e * step[i]);
      if (d == 0)
        continue;
      lambda[i] += d;
      maxerr = std::max(maxerr, std::abs(d) / step[i]);
      for (int j = 0; j < n; ++j) {
        y[j] += d * g[j];
        z[j] = std::clamp(y[j], -r[j], r[j]);
      }
    }
    if (maxerr < 1e-8)
      return it + 1;
  }
  return sweeps;
}
// A chain in the normal bundle of the fixed-time reference. Discrete only
// for *seeding*. Costs do not authorize release. Midpoints inform knot pairs.
extern "C" double ribbon11(Scene *s, const Pose *q, const V *dir, int n,
                           int range, double h, double target, double bend,
                           Pose *out) {
  int m = range * 2 + 1;
  const double inf = 1e16;
  using Vec = std::vector<double>;
  Vec dp(m * m, inf), next(m * m), cost(m), mid(2 * m - 1);
  std::vector<int> parent((n + 1) * m * m, -1);
  auto risk = [&](Pose p) {
    Hit z;
    s->query(p, target, &z, 1);
    double gap = std::max(0., target - z.d);
    return 1300 * gap * gap + 18 * gap;
  };
  auto off = [&](int k, int i) { return dir[k] * (h * (i - range)); };
  dp[range * m + range] = 0;
  for (int k = 1; k <= n; k++) {
    int l = k == n ? range : 0, r = k == n ? range : m - 1;
    for (int b = l; b <= r; b++) {
      V u = off(k, b);
      cost[b] = .15 * u.sq() + risk({q[k].p + u, q[k].a});
    }
    Pose center = (q[k] + q[k - 1]) * .5;
    V norm = (dir[k] + dir[k - 1]) * .5;
    for (int i = 0; i < 2 * m - 1; ++i)
      mid[i] = risk({center.p + norm * ((i - 2 * range) * h * .5), center.a});
    std::fill(next.begin(), next.end(), inf);
    for (int a = 0; a < m; a++)
      for (int b = l; b <= r; b++) {
        V change = off(k, b) - off(k - 1, a);
        double inertia = 2.5 * change.sq();
        if (k == 1 || k == n)
          inertia *= 2.;
        double base = cost[b] + mid[a + b] + inertia;
        int key = a * m + b;
        for (int p = 0; p < m; p++) {
          double prev = dp[p * m + a];
          if (prev >= inf)
            continue;
          V last = k == 1 ? V{} : off(k - 1, a) - off(k - 2, p);
          double v = prev + base + bend * (change - last).sq();
          if (v < next[key]) {
            next[key] = v;
            parent[k * m * m + key] = p;
          }
        }
      }
    dp.swap(next);
  }
  int a = 0, b = range;
  auto best = inf;
  for (int i = 0; i < m; i++) {
    double v = dp[i * m + range] + bend * off(n - 1, i).sq();
    if (v < best) {
      best = v;
      a = i;
    }
  }
  if (best >= inf)
    return -1;
  out[n] = q[n];
  out[0] = q[0];
  for (int k = n; k >= 2; --k) {
    out[k - 1] = {q[k - 1].p + off(k - 1, a), q[k - 1].a};
    int p = parent[k * m * m + a * m + b];
    b = a;
    a = p;
  }
  return best;
}
#include "planes11.hpp"

extern "C" void prune11(Scene *s, int k) { s->prune = k != 0; }
#include "lazy11.hpp"
#include "dynamic11.hpp"
#include "observe11.hpp"
#include "front11.hpp"
#include "collector11.hpp"
#include "elastic11.hpp"
#include "reduce11.hpp"
#include "limits11.hpp"
#include "reach11.hpp"
