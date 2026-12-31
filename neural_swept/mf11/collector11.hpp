// Reuse every unresolved proof branch for optimization. Dropping a row only
// changes a proposal. A proof is never inferred from the final row count.
namespace mf11 {
struct Collector {
  Scene &s;
  const double *t;
  int budget, levels, mode;
  double lower = 1e100, upper = 1e100;
  int status = 1, work = 0;
  std::vector<Hit> pool;
  void record(Hit h, int i, double l, double r) {
    if (h.id == -10 || h.d >= .145)
      return;
    h.part = i;
    h.t = (l + r) * .5;
    h.l = l;
    h.h = r;
    pool.push_back(h);
  }
  void collect(const Curve &b, int i, double l, double r, int d) {
    if (work >= budget) {
      if (status == 1)
        status = -1;
      return;
    }
    Curve a, c;
    Pose p = split(b, a, c);
    if (!p.valid()) {
      status = -2;
      return;
    }
    ++work;
    double move = 0.;
    for (auto &x : b)
      move =
          std::max(move, (x.p - p.p).norm() + s.radius * std::abs(x.a - p.a));
    double need = safe + move + 1.e-8;
    Hit h[3];
    int k = mode == 2 ? 3 : 1;
    s.query(p, std::max(.145, need + 1e-7), h, k);
    s.count.depth = std::max(s.count.depth, int64_t(d));
    const double gap = h[0].d;
    if (h[0].id != -10)
      upper = std::min(upper, gap);
    bool violation = gap < safe;
    if (violation || mode || d == 11) {
      for (int j = 0; j < k; ++j)
        record(h[j], i, l, r);
    }
    if (gap >= need) {
      lower = std::min(lower, gap - move - 1.e-8);
      return;
    }
    if (violation) {
      if (status != -2)
        status = 0;
      if (d >= levels)
        return;
    }
    if (d >= 11) {
      if (status == 1)
        status = -1;
      return;
    }
    // Once any rejection exists we may cap the depth elsewhere for proposal
    // generation. This never changes a failing candidate to a passing one.
    if (status != 1 && d >= levels + 1)
      return;
    ++s.count.splits;
    double m = (l + r) * .5;
    collect(a, i, l, m, d + 1);
    collect(c, i, m, r, d + 1);
  }
  int select(Hit *out, int maxrows) {
    std::stable_sort(pool.begin(), pool.end(),
                     [](Hit a, Hit b) { return a.d < b.d; });
    int m = 0;
    for (auto h : pool) {
      bool close = false;
      double u = h.part + h.t / t[int(h.part)];
      for (int i = 0; i < m && !close; i++) {
        Hit v = out[i];
        double z = v.part + v.t / t[int(v.part)];
        close = std::abs(u - z) < .31 && h.n.dot(v.n) > .96 &&
                std::abs(h.yaw - v.yaw) < .22 * s.radius;
      }
      if (!close)
        out[m++] = h;
      if (m == maxrows)
        break;
    }
    return m;
  }
};
} // namespace mf11
extern "C" int collect11(Scene *s, const Curve *ctrl, const double *t, int n,
                         int level, int mode, Hit *out, int maxrows,
                         double *metrics) {
  Collector a{*s, t, 30000, level, mode, 1e100, 1e100, 1, 0, {}};
  for (int i = 0; i < n; i++) {
    ++s->count.segments;
    a.collect(ctrl[i], i, 0, t[i], 0);
  }
  metrics[0] = a.status == 1 ? a.lower : -1e100;
  metrics[1] = a.upper;
  metrics[2] = a.work;
  metrics[3] = a.status;
  metrics[4] = a.pool.size();
  return a.status == 1 ? 0 : a.select(out, maxrows);
}
