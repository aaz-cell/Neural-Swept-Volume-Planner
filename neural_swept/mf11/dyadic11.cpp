// Independent post-hoc auditor. Inputs denote their exact binary64 values.
// interval arithmetic with 40 fractional bits for polynomial and trig bounds,
// 26 fractional bits for outer cell geometry. No optimizer/GEOS calls.
// A failure here means no certificate. It does not imply a collision.
#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <limits>
#include <vector>
namespace proof {
using std::min;
using std::max;
using Int = std::int64_t;
using Big = __int128;
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
constexpr Int q = 1LL << 40, lim = 1LL << 59, grid = 1LL << 26,
              scale = q / grid;
constexpr Int SAFE = (grid * 9 + 99) / 100;
constexpr Int HALF_PI = 1727108826178; // lower bound, proved in test_dyadic.py
struct Invalid {};
inline Int guard(Int v) {
  if (v <= -lim || v >= lim)
    throw Invalid{};
  return v;
}
inline Int down(Big x, Int m) {
  Big y = x >= 0 ? x / m : -((-x + m - 1) / m);
  if (y <= -lim || y >= lim)
    throw Invalid{};
  return Int(y);
}
inline Int up(Big x, Int m) { return -down(-x, m); }
struct Interval {
  Int l, h;
  Interval(Int a = 0) : l(a), h(a) {}
  Interval(Int a, Int b) : l(guard(a)), h(guard(b)) {
    if (l > h)
      throw Invalid{};
  }
  Int mag() const { return max(-l, h); }
  Int mid() const { return (l + h) / 2; }
  Int err(Int p) const { return max(h - p, p - l); }
};
using A = Interval;
A operator+(A a, A b) { return {a.l + b.l, a.h + b.h}; }
A operator-(A a, A b) { return {a.l - b.h, a.h - b.l}; }
A product(A a, A b, Int m = q) {
  Big x = Big(a.l) * b.l, y = Big(a.l) * b.h, z = Big(a.h) * b.l,
      t = Big(a.h) * b.h;
  return {down(min(min(x, y), min(z, t)), m), up(max(max(x, y), max(z, t)), m)};
}
A mul(A a, Int num, Int den = 1) {
  if (num >= 0)
    return {down(Big(a.l) * num, den), up(Big(a.h) * num, den)};
  return {down(Big(a.h) * num, den), up(Big(a.l) * num, den)};
}
A range(double f, double g) {
  if (!std::isfinite(f) || !std::isfinite(g) || f <= -0x1p19 || g >= 0x1p19 ||
      f > g)
    throw Invalid{};
  return {Int(std::floor(f * q)), Int(std::ceil(g * q))};
}
A exact(double x) { return range(x, x); }
void trig(Int theta, A &s, A &c) {
  // reduce argument with a proven interval for pi/2. Reduction index
  // need not be the nearest integer; the explicit range check suffices.
  Int k = (theta + (theta >= 0 ? 1 : -1) * (HALF_PI / 2)) / HALF_PI;
  A x = A(theta) - mul(A(HALF_PI, HALF_PI + 1), k);
  if (x.mag() > q)
    throw Invalid{};
  A neg = A(0) - product(x, x);
  s = x;
  c = q;
  A so = s, co = c;
  for (Int j = 2; j <= 16; j += 2) {
    co = product(co, neg, q * j * (j - 1));
    so = product(so, neg, q * j * (j + 1));
    c = c + co;
    s = s + so;
  }
  // Taylor remainders for |x|<=1 <=1/18!, 1/19!. Both <1/q.
  s = s + A(-1, 1);
  c = c + A(-1, 1);
  A t = s;
  switch ((k % 4 + 4) % 4) {
  case 1:
    s = c;
    c = A(0) - t;
    break;
  case 2:
    s = A(0) - s;
    c = A(0) - c;
    break;
  case 3:
    s = A(0) - c;
    c = t;
    break;
  }
}
using Curve = std::array<std::array<A, 3>, 6>;
const int binom[6][6] = {{1},          {1, 1},          {1, 2, 1},
                         {1, 3, 3, 1}, {1, 4, 6, 4, 1}, {1, 5, 10, 10, 5, 1}};
Curve controls(const double *c, double duration, int derivative) {
  if (!(duration > 0 && duration < 1.e4))
    throw Invalid{};
  Curve p{};
  for (int a = 0; a < 3; ++a) {
    for (int j = 0; j + derivative < 6; ++j) {
      double l = c[(j + derivative) * 3 + a], h = l;
      for (int r = 0; r < j; ++r) {
        l = std::nextafter(l * duration, -INFINITY);
        h = std::nextafter(h * duration, INFINITY);
      }
      A term = range(l, h);
      for (int r = 1; r <= derivative; ++r)
        term = mul(term, j + r);
      for (int i = j; i < 6; ++i)
        p[i][a] = p[i][a] + mul(term, binom[i][j], binom[5][j]);
    }
  }
  return p;
}
void split(const Curve &p, Curve &a, Curve &b) {
  Curve t = p;
  a[0] = t[0];
  b[5] = t[5];
  for (int i = 1; i <= 5; ++i) {
    for (int j = 0; j <= 5 - i; ++j)
      for (int k = 0; k < 3; ++k) {
        A x = t[j][k], y = t[j + 1][k];
        t[j][k] = A(down(x.l + y.l, 2), up(x.h + y.h, 2));
      }
    a[i] = t[0];
    b[5 - i] = t[5 - i];
  }
}
inline Big sq(Int x) { return Big(x) * x; }
struct Pt {
  Int x, y;
  Pt operator-(Pt p) const { return {x - p.x, y - p.y}; }
};
inline Big cross(Pt a, Pt b) { return Big(a.x) * b.y - Big(a.y) * b.x; }
inline Big dot(Pt a, Pt b) { return Big(a.x) * b.x + Big(a.y) * b.y; }
inline bool close(Pt a, Pt b, Pt p, Int radius) {
  Pt e = b - a, t = p - a;
  Big u = dot(e, t), v = dot(e, e);
  if (u <= 0)
    return dot(t, t) <= sq(radius);
  if (u >= v)
    return dot(p - b, p - b) <= sq(radius);
  Big z = cross(e, t);
  return z * z <= sq(radius) * v;
}
// SAT for a closed segment and axis-aligned box plus all vertex-edge
// pairs for positive clearance. Exact integer tests, including tangency.
bool clear(const std::vector<Pt> &poly, Pt lo, Pt hi, Int margin, bool disc) {
  int winding = 0;
  Pt b = poly.back();
  for (auto a : poly) {
    // Explicit guard on all coordinate differences entering squared products.
    constexpr Int d = 1LL << 30;
    if (a.x - lo.x >= d || hi.x - a.x >= d || a.y - lo.y >= d ||
        hi.y - a.y >= d || std::abs(a.x - b.x) >= d ||
        std::abs(a.y - b.y) >= d || margin >= d)
      throw Invalid{};
    Big v = cross(b - a, lo - a);
    winding += a.y <= lo.y && b.y > lo.y && v > 0;
    winding -= a.y > lo.y && b.y <= lo.y && v < 0;
    if (disc) {
      if (close(a, b, lo, margin))
        return false;
    } else {
      Int dx = max({lo.x - a.x, a.x - hi.x, Int(0)}),
          dy = max({lo.y - a.y, a.y - hi.y, Int(0)});
      if (sq(dx) + sq(dy) <= sq(margin))
        return false;
      if (max(a.x, b.x) >= lo.x - margin && min(a.x, b.x) <= hi.x + margin &&
          max(a.y, b.y) >= lo.y - margin && min(a.y, b.y) <= hi.y + margin) {
        Big low = v, high = v;
        for (Pt p : {lo, hi, Pt{lo.x, hi.y}, Pt{hi.x, lo.y}}) {
          Big s = cross(b - a, p - a);
          low = min(low, s);
          high = max(high, s);
          if (close(a, b, p, margin))
            return false;
        }
        if (low <= 0 && high >= 0 && max(a.x, b.x) >= lo.x &&
            min(a.x, b.x) <= hi.x && max(a.y, b.y) >= lo.y &&
            min(a.y, b.y) <= hi.y)
          return false;
      }
    }
    b = a;
  }
  return winding == 0;
}
struct Body {
  A x, y;
};
struct Proof {
  const std::uint8_t *map;
  Int rows, cols;
  bool disc;
  A pitch, ox, oy, oa, cs, sn;
  Int radius = 0, limit;
  std::vector<Body> shape;
  std::vector<Pt> poly;
  Int *out;
  void frame(Curve &p) const {
    for (auto &t : p) {
      A x = t[0] - ox, y = t[1] - oy;
      t[0] = product(cs, x) + product(sn, y);
      t[1] = product(cs, y) - product(sn, x);
      t[2] = t[2] - oa;
    }
  }
  bool tube(const Curve &p) {
    Int center[3];
    for (int k = 0; k < 3; ++k) {
      Int l = p[0][k].l, h = p[0][k].h;
      for (auto &t : p) {
        l = min(l, t[k].l);
        h = max(h, t[k].h);
      }
      center[k] = (l + h) / 2;
    }
    Int shift = 0;
#ifdef AXIAL11
    // Differences to a single fixed translation. For a rectangle one can
    // move the obstacle by the *negative* of the translation uncertainty.
    // This is exact in the direction parallel to a straight wall.
    Int dx = 0, dy = 0, turn_max = 0;
#endif
    for (auto &t : p) {
      Int turn = up(Big(radius) * t[2].err(center[2]), q);
#ifdef AXIAL11
      dx = max(dx, t[0].err(center[0]));
      dy = max(dy, t[1].err(center[1]));
      turn_max = max(turn_max, turn);
#endif
      shift = max(shift, t[0].err(center[0]) + t[1].err(center[1]) + turn);
    }
    if (shift > q)
      return false;
    A s, c;
    trig(center[2], s, c);
    Pt l{lim, lim}, h{-lim, -lim};
    poly.clear();
    Int extra = 0;
    for (auto v : shape) {
      A x = A(center[0]) + product(c, v.x) - product(s, v.y);
      A y = A(center[1]) + product(s, v.x) + product(c, v.y);
      Pt w{x.mid() / scale, y.mid() / scale};
      extra = max(extra, x.err(w.x * scale) + y.err(w.y * scale));
      poly.push_back(w);
      l.x = min(l.x, w.x);
      l.y = min(l.y, w.y);
      h.x = max(h.x, w.x);
      h.y = max(h.y, w.y);
    }
    Int mx = 0, my = 0;
#ifdef AXIAL11
    if (!disc) {
      mx = up(dx, scale);
      my = up(dy, scale);
      shift = turn_max;
    }
#endif
    Int m = SAFE + up(extra + shift, scale);
    // BARN obstacles are full discs inside their cells. For both kinds
    // subtract the map wall distance even when all cells are free.
    Int xmin = l.x - m - mx, ymin = l.y - m - my, xmax = h.x + m + mx,
        ymax = h.y + m + my;
    if (xmin <= 0 || ymin <= 0 || xmax >= down(Big(cols) * pitch.l, scale) ||
        ymax >= down(Big(rows) * pitch.l, scale))
      return false;
    Int y0 = max(Int(0), down(Big(ymin) * scale, pitch.h) - 1),
        y1 = min(rows - 1, up(Big(ymax) * scale, pitch.l));
    Int x0 = max(Int(0), down(Big(xmin) * scale, pitch.h) - 1),
        x1 = min(cols - 1, up(Big(xmax) * scale, pitch.l));
    for (Int y = y0; y <= y1; ++y)
      for (Int x = x0; x <= x1; ++x) {
        if (!map[y * cols + x])
          continue;
        ++out[2];
        if (disc) {
          A xx = mul(pitch, 2 * x + 1, 2), yy = mul(pitch, 2 * y + 1, 2);
          Pt pt{xx.mid() / scale, yy.mid() / scale};
          Int pad =
              up(xx.err(pt.x * scale) + yy.err(pt.y * scale) + up(pitch.h, 2),
                 scale);
          if (!clear(poly, pt, pt, m + pad, true))
            return false;
        } else {
          Pt a{down(Big(x) * pitch.l, scale), down(Big(y) * pitch.l, scale)};
          Pt b{up(Big(x + 1) * pitch.h, scale),
               up(Big(y + 1) * pitch.h, scale)};
          a.x -= mx;
          a.y -= my;
          b.x += mx;
          b.y += my;
          if (!clear(poly, a, b, m, false))
            return false;
        }
      }
    ++out[1];
    return true;
  }
  bool prove(const Curve &p, int depth, int der = 0) {
    ++out[der ? 4 : 0];
    if (out[0] + out[4] > limit)
      return false;
    out[3] = max(Int(depth), out[3]);
    bool ok = true;
    if (der) {
      const int r = der == 1 ? 125 : 155, k = der == 1 ? 210 : 450;
      for (auto &t : p)
        if (sq(t[0].mag()) + sq(t[1].mag()) > sq(q * r / 100) ||
            t[2].mag() > q * k / 100) {
          ok = false;
          break;
        }
    } else
      ok = tube(p);
    if (ok)
      return true;
    if (depth >= 24)
      return false;
    Curve a, b;
    split(p, a, b);
    return prove(a, depth + 1, der) && prove(b, depth + 1, der);
  }
};
} // namespace proof
extern "C" int dyadic11(const std::uint8_t *map, int h, int w, double r,
                        int discs, const double *origin, const double *body,
                        int count, const double *c, const double *t, int n,
                        std::int64_t limit, std::int64_t *out) {
  using namespace proof;
  try {
    volatile double den = std::numeric_limits<double>::denorm_min();
    if (den * 2.0 == 0 || std::fegetround() != FE_TONEAREST ||
        !(r > 1.e-5 && r <= 4) || h <= 0 || w <= 0 || h > 1000000 ||
        w > 1000000 || count < 3 || count > 10000 || n < 1 || n > 1000000 ||
        limit < 1 || limit > 100000000)
      return -1;
    Proof a{};
    a.map = map;
    a.rows = h;
    a.cols = w;
    a.disc = discs;
    a.pitch = exact(r);
    a.ox = exact(origin[0]);
    a.oy = exact(origin[1]);
    a.oa = exact(origin[2]);
    a.limit = limit;
    a.out = out;
    A s, c0;
    trig(a.oa.mid(), s, c0);
    Int pad = a.oa.err(a.oa.mid());
    a.cs = c0 + A(-pad, pad);
    a.sn = s + A(-pad, pad);
    for (int j = 0; j < count; ++j) {
      A x = exact(body[2 * j]), y = exact(body[2 * j + 1]);
      a.radius = max(a.radius, x.mag() + y.mag());
      a.shape.push_back({x, y});
    }
    if (a.radius > 4 * q)
      return -1;
    a.poly.reserve(count);
    Curve prev[3]{};
    Int join = 0;
    for (int i = 0; i < n; ++i) {
      out[5] = i;
      for (int d = 0; d <= 2; ++d) {
        auto p = controls(c + 18 * i, t[i], d);
        if (i)
          for (int j = 0; j < 3; ++j)
            join = max(join, (prev[d][5][j] - p[0][j]).mag());
        if (d && i == 0)
          for (auto v : p[0])
            join = max(join, v.mag());
        if (d && i == n - 1)
          for (auto v : p[5])
            join = max(join, v.mag());
        prev[d] = p;
        if (d == 0)
          a.frame(p);
        if (!a.prove(p, 0, d))
          return d == 0 ? 0 : -d - 1;
      }
    }
    out[6] = join;
    return join <= q / 10000000 ? 1 : -4;
  } catch (...) {
    return -1;
  }
}
