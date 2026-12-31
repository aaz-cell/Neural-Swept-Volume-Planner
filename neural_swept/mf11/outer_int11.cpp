// Offline impossibility test. A mask bit is one common obstacle for the
// entire closed pose box. Surviving a test is not a safety certificate.
#include "dyadic11.cpp"
namespace contrary {
using namespace proof;
constexpr Int target = (grid * 9) / 100 - 1;   // strictly below 9/100
constexpr Int eps = (grid + 999999) / 1000000; // one micrometre
Int sqrt_up(Big s) {
  Int a = 0, b = 1LL << 46;
  if (s < 0 || s > sq(b))
    throw Invalid{};
  while (a < b) {
    Int m = (a + b) / 2;
    if (sq(m) < s)
      a = m + 1;
    else
      b = m;
  }
  return a;
}
Int nearest(A x) { return down(x.mid() + scale / 2, scale); }
Int err(A x, Int p) { return up(x.err(p * scale), scale); }
struct Rep {
  std::vector<Pt> poly;
  Int delta = 0, reach = 0;
  Rep(const double *b, int n, A px, A py, A angle, A mx = 0, A my = 0) {
    if (n < 3 || n > 1000 || mx.mag() > q || my.mag() > q)
      throw Invalid{};
    Int a = angle.mid();
    A si, co;
    trig(a, si, co);
    // Sine and cosine are 1-Lipschitz.
    A extra(-angle.err(a), angle.err(a));
    si = si + extra;
    co = co + extra;
    for (int i = 0; i < n; ++i) {
      A x = exact(b[2 * i]) - mx, y = exact(b[2 * i + 1]) - my;
      if (x.mag() > 3 * q || y.mag() > 3 * q)
        throw Invalid{};
      reach = max(reach, sqrt_up(sq(x.mag()) + sq(y.mag())));
      A u = px + product(x, co) - product(y, si),
        v = py + product(x, si) + product(y, co);
      Pt p{nearest(u), nearest(v)};
      delta = max(delta, err(u, p.x) + err(v, p.y));
      poly.push_back(p);
    }
  }
};
int masks(const double *b, int n, const double *m, int f, int k,
          unsigned char *out, Int *details) {
  if (f < 2 || f > 128 || k < 8 || k > 1024)
    throw Invalid{};
  A mx = exact(m[0]), my = exact(m[1]);
  Int span = up(sqrt_up(Big(2) * grid * grid), 2 * f);
  for (int w = 0; w < k; ++w) {
    Rep ref(b, n, 0, 0, mul(A(HALF_PI, HALF_PI + 1), 4 * w, k), mx, my);
    // |R(a)x - R(b)x| <= radius * |a-b|. Half bin is pi/k.
    Int arc = up(Big(ref.reach) * 2 * (HALF_PI + 1), q * k);
    Int margin = target - span - up(arc, scale) - eps - 2 - ref.delta;
    if (margin < 0)
      throw Invalid{};
    details[0] = min(details[0], margin);
    details[1] = max(details[1], ref.delta);
    details[2] = ref.reach;
    for (int y = 0; y < f; ++y)
      for (int x = 0; x < f; ++x) {
        Int u = grid * (2 * x + 1) / (2 * f), v = grid * (2 * y + 1) / (2 * f);
        int bit = 0, mask = 0;
        for (int i = -1; i <= 1; ++i)
          for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0)
              continue;
            Pt lo{j * grid - u, i * grid - v}, hi{lo.x + grid, lo.y + grid};
            if (!clear(ref.poly, lo, hi, margin, false))
              mask |= 1 << bit;
            ++bit;
          }
        out[(y * f + x) * k + w] = static_cast<unsigned char>(mask);
      }
  }
  return 1;
}
// Full occupied squares via shrunken integer rectangles. Cylinders use a
// lower radius and account for error in both coordinates of the centre.
int endpoint(const double *b, int n, const double *pose, const double *origin,
             double r, int H, int W, int discs, const unsigned char *occ,
             Int *result) {
  if (origin[2] != 0 || r < .001 || r > 2 || H < 1 || W < 1 || H > 4096 ||
      W > 4096)
    throw Invalid{};
  Rep a(b, n, exact(pose[0]) - exact(origin[0]),
        exact(pose[1]) - exact(origin[1]), exact(pose[2]));
  A res = exact(r);
  Int margin = target - a.delta - eps;
  if (margin <= 0)
    throw Invalid{};
  Int w = down(res.l * W, scale), h = down(res.l * H, scale);
  Int xmin = w, xmax = 0, ymin = h, ymax = 0;
  for (auto p : a.poly) {
    xmin = min(xmin, p.x);
    xmax = max(xmax, p.x);
    ymin = min(ymin, p.y);
    ymax = max(ymax, p.y);
    if (p.x <= margin || p.y <= margin || w - p.x <= margin ||
        h - p.y <= margin) {
      result[0] = -1;
      result[1] = margin;
      return 1;
    }
  }
  auto cell = [&](Int x) {
    return int(max(Int(0), down(Big(max(Int(0), x)) * scale, res.h) - 2));
  };
  // Missing a candidate would only reduce the number of negative witnesses.
  for (int i = cell(ymin - margin);
       i < H && Big(i) * res.l <= Big(ymax + margin) * scale; ++i)
    for (int j = cell(xmin - margin);
         j < W && Big(j) * res.l <= Big(xmax + margin) * scale; ++j) {
      if (!occ[i * W + j])
        continue;
      Pt lo{up(Big(res.h) * j, scale), up(Big(res.h) * i, scale)};
      Pt hi{down(Big(res.l) * (j + 1), scale),
            down(Big(res.l) * (i + 1), scale)};
      Int use = margin;
      if (discs) {
        A u = mul(res, 2 * j + 1, 2), v = mul(res, 2 * i + 1, 2);
        lo = hi = Pt{nearest(u), nearest(v)};
        use += down(res.l, 2 * scale) - err(u, lo.x) - err(v, lo.y);
      }
      if (!clear(a.poly, lo, hi, use, discs)) {
        result[0] = i * W + j;
        result[1] = margin;
        return 1;
      }
    }
  return 0;
}
} // namespace contrary
extern "C" int outer_cells11(const double *b, int n, const double *m, int f,
                             int k, unsigned char *out, proof::Int *z) {
  try {
    z[0] = proof::grid;
    z[1] = 0;
    return contrary::masks(b, n, m, f, k, out, z);
  } catch (...) {
    return -1;
  }
}
extern "C" int outer_endpoint11(const double *b, int n, const double *p,
                                const double *o, double h, int rows, int cols,
                                int discs, const unsigned char *occ,
                                proof::Int *z) {
  try {
    return contrary::endpoint(b, n, p, o, h, rows, cols, discs, occ, z);
  } catch (...) {
    return -1;
  }
}
extern "C" int outer_marker11(const double *p, const double *m,
                              proof::Int *out) {
  try {
    using namespace proof;
    A t = exact(p[2]), s, c;
    trig(t.mid(), s, c);
    A e(-t.err(t.mid()), t.err(t.mid()));
    s = s + e;
    c = c + e;
    A x = exact(m[0]), y = exact(m[1]);
    A u = exact(p[0]) + product(x, c) - product(y, s),
      v = exact(p[1]) + product(x, s) + product(y, c);
    out[0] = u.l;
    out[1] = u.h;
    out[2] = v.l;
    out[3] = v.h;
    out[4] = t.l;
    out[5] = t.h;
    return 1;
  } catch (...) {
    return -1;
  }
}
