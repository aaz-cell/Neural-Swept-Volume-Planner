// One single-cell translation at fixed yaw. For a closed rectangle, each
// coordinate's closest point along a displacement no longer than the width
// of the rectangle occurs at an endpoint. The two axes may choose different
// endpoints. Four corner translations certify the entire swept rectangle.
// For a diagonal, failure to certify all corners is not evidence of collision.
#include "raster11.cpp"
namespace mf11 {
struct CellArc : Raster {
  int mode;
#ifdef MF11_FLAT
  bool flat = false, larger = false, thin = false;
#endif
  std::vector<Bits> vertex;
  long long nodes = 0, transitions = 0, failures = 0, checks = 0;
  CellArc(Scene &s, int k, int type)
      : Raster(s, k, s.origin.a, 0), mode(type), vertex(k) {}
  void price(int a, Bits &stencil) {
    setup();
    stencil.ready = true;
    ++prepriced;
    s.poly.reset(s.body, Pose{{0, 0}, a * tau / angles});
    V edge{s.r * .5, s.r * .5};
    for (int y = -radius; y <= radius; ++y) {
      uint64_t bits = 0;
      for (int x = -radius; x <= radius; ++x) {
        ++trials;
        V p{s.r * x, s.r * y};
        if (p.norm() > s.radius + .708 * s.r + safe + 1e-7)
          continue;
        ++s.count.pairs;
        ++s.count.poses;
        auto h = s.poly.rect({p - edge, p + edge});
        if (h.d <= safe + 2.e-8)
          bits |= uint64_t(1) << (x + radius);
      }
      if (bits)
        stencil.list.push_back({y, bits});
    }
  }
  bool valid(int y, int x, int a) {
    ++nodes;
    auto &stencil = vertex[a];
    if (!stencil.ready)
      price(a, stencil);
    int base = x + 64 - radius, q = base % 64;
    for (const auto &e : stencil.list) {
      ++wordcount;
      int row = y + e.dr;
      if (row < 0 || row >= nr)
        return false;
      const uint64_t *u = &bits[row * stride + base / 64];
      uint64_t data = u[0] >> q;
      if (q)
        data |= u[1] << (64 - q);
      if (data & e.word)
        return false;
    }
    return true;
  }
  int wrap(int i) const { return (i % angles + angles) % angles; }
  bool allow_step(int y, int x, int a, int Y, int X, int A, Pose, Pose) {
    ++transitions;
    if (a != A) {
      // Opposite motion has the same set of swept positions.
      return allow(y, x, wrap(std::min(a, A)), 8);
    }
    int angle = wrap(a);
    if (!mode) {
      for (int i = 0; i < 8; ++i)
        if (Y - y == dy[i] && X - x == dx[i])
          return allow(y, x, angle, i);
      return false;
    }
    if (!valid(Y, X, angle))
      return false;
    // The start pose has already been checked by the incoming edge.
    if (y == Y || x == X)
      return true;
    if (valid(y, X, angle) && valid(Y, x, angle))
      return true;
    ++failures;
    if (mode == 1)
      return false;
    ++checks;
    for (int i = 4; i < 8; ++i)
      if (Y - y == dy[i] && X - x == dx[i])
        return allow(y, x, angle, i);
    return false;
  }
};
} // namespace mf11
#define MF11_CUSTOM_ARCS CellArc
#include "lift11.cpp"
#undef MF11_CUSTOM_ARCS
extern "C" int cell11(Scene *s, const Pose *q, int nq, int k, double weight,
                      int count, double sec, int mode, Pose *out, int cap,
                      double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->discs || k < 4 || k > 64 || nq < 2 ||
      cap < 2 || sec <= 0 || mode < 0 || mode > 2)
    return -2;
  try {
    mf11::CellArc edges(*s, k, mode);
    if (edges.radius > 31)
      return -2;
    mf11::Lift e(*s, 1, k, weight, count, sec, false);
    e.edges = &edges;
    int code = e.search(q, nq, out, cap);
    int i = 0;
    for (auto v : {(long long)e.expanded, (long long)e.checks, edges.nodes,
                   edges.transitions, edges.failures, edges.checks,
                   (long long)edges.trials, (long long)edges.wordcount,
                   (long long)edges.prepriced})
      info[i++] = double(v);
    return code;
  } catch (...) {
    return -2;
  }
}
extern "C" int cell_test11(Scene *s, int k, const int *batch, int m, int *out) {
  if (k < 4 || k > 64 || s->discs)
    return 0;
  mf11::CellArc g(*s, k, 1);
  if (g.radius > 31)
    return 0;
  for (int i = 0; i < m; ++i) {
    const int *rec = batch + 4 * i;
    int y = rec[0], x = rec[1], a = rec[2], j = rec[3], y1 = y + g.dy[j],
        x1 = x + g.dx[j];
    Pose p = g.pose(y, x, a), z = g.pose(y1, x1, a);
    out[3 * i] = g.valid(y, x, a) && g.allow_step(y, x, a, y1, x1, a, p, z);
    out[3 * i + 1] = g.check(*s, p, z);
    out[3 * i + 2] = g.allow(y, x, a, j);
  }
  return 1;
}
