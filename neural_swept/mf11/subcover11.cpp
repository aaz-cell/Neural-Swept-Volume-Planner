// Optional optimisation-time certificate. All independent admission gates
// remain unchanged. Nothing in this module can authorize a release.
#include "solid11.cpp"

namespace mf11 {
namespace subcover {
// A local orthogonal projection of the swept polygon. At an interval
// with heading h+dh the neglected second-order term has norm at most
// R dh^2/2. The weighted sum of squared Bernstein controls dominates
// the square of the weighted sum. Vertices suffice for outer supports.
static bool axial(Scene &s, const Curve &b, Pose middle, double need,
                  int64_t *stats) {
  if (s.rows <= 0)
    return false;
  Pose mid{s.toLocal(middle.p - s.origin.p), middle.a - s.origin.a};
  Rot rot(mid.a);
  Pose p[6];
  double guard[6];
  for (int j = 0; j < 6; ++j) {
    p[j] = {s.toLocal(b[j].p - s.origin.p), b[j].a - middle.a};
    guard[j] = 0.5 * s.radius * p[j].a * p[j].a;
  }
  V lo{1.e100, 1.e100}, hi{-1.e100, -1.e100};
  for (auto v : s.body) {
    V d = rot(v);
    for (int j = 0; j < 6; ++j) {
      V u = p[j].p + d + d.left() * p[j].a;
      V e{guard[j], guard[j]};
      lo = low(lo, u - e);
      hi = high(hi, u + e);
    }
  }
  if (!(lo.x > need && lo.y > need && hi.x + need < s.r * s.cols &&
        hi.y + need < s.r * s.rows))
    return false;
  const int x0 = std::max(0, int(std::floor((lo.x - need) / s.r)) - 1);
  const int x1 = std::min(s.cols - 1, int(std::floor((hi.x + need) / s.r)) + 1);
  const int y0 = std::max(0, int(std::floor((lo.y - need) / s.r)) - 1);
  const int y1 = std::min(s.rows - 1, int(std::floor((hi.y + need) / s.r)) + 1);
  if (int64_t(x1 - x0 + 1) * (y1 - y0 + 1) > 4096)
    return false;
  for (int i = y0; i <= y1; ++i)
    for (int j = x0; j <= x1; ++j) {
      ++stats[2];
      if (!s.grid[i * s.cols + j])
        continue;
      ++stats[3];
      // Distance to the complete box or to the uninflated cylinder axis.
      const double half = s.discs ? 0. : s.r * .5;
      V c{s.r * (j + .5), s.r * (i + .5)};
      const double x = std::max({lo.x - c.x - half, c.x - half - hi.x, 0.});
      const double y = std::max({lo.y - c.y - half, c.y - half - hi.y, 0.});
      const double rad = need + (s.discs ? s.r * .5 : 0.);
      if (x * x + y * y <= rad * rad)
        return false;
    }
  return true;
}
struct Runner {
  Scene &scene;
  int depth, mode;
  int64_t *stats;
  int calls = 0;
  double lower = 1.e100, upper = 1.e100;
  Hit witness{};
  // Let M be 5 times the largest step in the control polygon. At the
  // old maximum depth D the norm of the deviation of any control from
  // the centre is <= M 2^{-(D-d)}/2 (de Casteljau and binomial weights).
  // Require enough margin even for that test. Otherwise use the original
  // witness routine with its original ordering, ties and stopping depth.
  bool complete(const Curve &b, Pose center, int d) {
    double delta = 0;
    for (int j = 1; j < 6; ++j)
      delta = std::max(delta, (b[j].p - b[j - 1].p).norm() +
                                  scene.radius * std::abs(b[j].a - b[j - 1].a));
    const double margin = std::ldexp(2.5 * delta, d - depth);
    if (!std::isfinite(margin) || margin > 0.04 || !std::isfinite(scene.radius))
      return false;
    double need = safe + margin + 1.e-7;
    ++stats[0];
    if (mode == 1)
      return axial(scene, b, center, need, stats);
    Hit discard;
    double estimate = 1.e100;
    Envelope cover(scene, b, center);
    const auto n = scene.count.pairs;
    int z = cover.prove(need, discard, estimate);
    stats[4] += scene.count.pairs - n;
    return z == 1;
  }
  int run(const Curve &b, int idx, double l, double h, int d) {
    Curve a, c;
    Pose center = split(b, a, c);
    if (!center.valid())
      return -2;
    if (d <= 4 && d + 1 < depth && complete(b, center, d)) {
      ++stats[1];
      lower = safe;
      return 1;
    }
    double e = 0.;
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
    int flag = run(a, idx, l, z.t, d + 1);
    return flag == 1 ? run(c, idx, z.t, h, d + 1) : flag;
  }
};
} // namespace subcover
} // namespace mf11
extern "C" __attribute__((visibility("default"))) int
subcover11(mf11::Scene *s, const mf11::Curve *b, const double *t, int n,
           int depth, mf11::Hit *w, double *summary, int *all, int mode,
           int64_t *stats) {
  using namespace mf11;
  if (n < 1 || depth > 24 || depth < 0 || mode < 1 || mode > 2)
    return -2;
  for (int i = 0; i < n; ++i)
    for (auto u : b[i])
      if (!u.valid() || std::abs(u.a) > 1.e4 || u.p.sq() > 1.e10)
        return -2;
  subcover::Runner runner{*s, depth, mode, stats};
  int status = 1;
  for (int i = 0; i < n; ++i) {
    ++s->count.segments;
    int state = runner.run(b[i], i, 0, t[i], 0);
    if (all)
      all[i] = state;
    if (state != 1) {
      if (status == 1 || state < status) {
        *w = runner.witness;
        status = state;
      }
      if (!all)
        break;
    }
  }
  summary[0] = status == 1 ? runner.lower : -1.e100;
  summary[1] = runner.upper;
  summary[2] = runner.calls;
  return status;
}
