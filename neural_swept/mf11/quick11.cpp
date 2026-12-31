// Same continuous edge test as lift11. Defer geometry to reachable
// vertices and remember only genuine endpoint violations. The time, angle,
// position and all hit-cache entries are local to this one search.
#include "lift11.cpp"
#include <unordered_map>
namespace mf11 {
struct SparseLift : Lift {
  using Lift::Lift;
  struct Label {
    double distance = 1e30;
    int predecessor = -1;
    bool closed = false;
    bool unavailable = false;
    bool queried = false;
  };
  int hitCache = 0, failed = 0, probed = 0;
  int visit(const Pose *q, int nq, Pose *out, int cap, bool cache) {
    Pose first = q[0], last = q[nq - 1];
    if (clear(first, last)) {
      out[0] = first;
      out[1] = last;
      return 2;
    }
    V start = s.toLocal(first.p - s.origin.p), lo = start, hi = start;
    for (int i = 1; i < nq; i++) {
      auto p = s.toLocal(q[i].p - s.origin.p);
      lo = low(lo, p);
      hi = high(hi, p);
    }
    double pad = 1. + 2.5 * s.radius;
    auto i0 = [&](double a) {
      return std::max(0, int(std::floor((a - pad - s.r * .5) / h)));
    };
    auto i1 = [&](double a, int dim) {
      return std::min((dim - 1) * phase,
                      int(std::ceil((a + pad - s.r * .5) / h)));
    };
    int x0 = i0(lo.x), y0 = i0(lo.y), ny = i1(hi.y, s.rows) - y0 + 1,
        nx = i1(hi.x, s.cols) - x0 + 1;
    double amin = (std::min(first.a, last.a) - s.origin.a) / da,
           amax = (std::max(first.a, last.a) - s.origin.a) / da;
    if (amin < -1e7 || amax > 1e7)
      return -2;
    int a0 = int(std::floor(amin)) - angles / 2;
    int na = int(std::ceil(amax)) + angles / 2 - a0 + 1;
    if (nx <= 0 || ny <= 0 || na <= 0 || double(nx) * ny * na > 2e9)
      return -2;
    std::unordered_map<int, Label> nodes;
    nodes.reserve(1024);
    auto pos = [&](int y, int x, int a) {
      return Pose{s.origin.p + s.toWorld({(x + x0) * h + .5 * s.r,
                                          (y + y0) * h + .5 * s.r}),
                  s.origin.a + (a0 + a) * da};
    };
    auto grid = [&](double u) { return int(std::round((u - .5 * s.r) / h)); };
    int sy = grid(start.y) - y0, sx = grid(start.x) - x0,
        sa = int(std::round((first.a - s.origin.a) / da)) - a0;
    auto id = [&](int y, int x, int a) { return (a * ny + y) * nx + x; };
    auto valid = [&](int y, int x, int a) {
      return y >= 0 && x >= 0 && a >= 0 && y < ny && x < nx && a < na;
    };
    auto estimate = [&](Pose a, Pose b) {
      return (a.p - b.p).norm() + .55 * s.radius * std::abs(a.a - b.a);
    };
    std::priority_queue<std::pair<double, int>> Q;
    auto offer = [&](int y, int x, int a, int par, Pose src, double base) {
      if (!valid(y, x, a))
        return;
      int b = id(y, x, a);
      Label &v = nodes[b];
      if (v.closed)
        return;
      if (v.unavailable) {
        ++hitCache;
        return;
      }
      auto dst = pos(y, x, a);
      double cost = base + estimate(src, dst);
      if (cost >= v.distance - 1.e-10)
        return;
      if (cache && !v.queried) {
        Hit h0;
        s.query(dst, safe, &h0, 1);
        ++probed;
        v.queried = true;
        if (h0.d < safe - 1.e-8) {
          v.unavailable = true;
          ++failed;
          return;
        }
      }
      if (!clear(src, dst))
        return;
      v.distance = cost;
      v.predecessor = par;
      Q.emplace(-cost - weight * estimate(dst, last), b);
    };
    offer(sy, sx, sa, -1, first, 0.);
    if (Q.empty() || estimate(first, pos(sy, sx, sa)) > h * .10) {
      for (int y = sy - 1; y <= sy + 1; ++y)
        for (int x = sx - 1; x <= sx + 1; ++x)
          for (int a = sa - 1; a <= sa + 1; ++a)
            offer(y, x, a, -1, first, 0.);
    }
    while (!Q.empty()) {
      int current = Q.top().second;
      Q.pop();
      auto &u = nodes.at(current);
      if (u.closed)
        continue;
      u.closed = true;
      int y = current / nx % ny, x = current % nx, a = current / (nx * ny);
      auto src = pos(y, x, a);
      if ((src.p - last.p).norm() <= h * 1.85 &&
          std::abs(src.a - last.a) <= 1.55 * da && clear(src, last)) {
        std::vector<Pose> path = {last};
        for (int i = current; i != -1; i = nodes.at(i).predecessor) {
          Pose z = pos(i / nx % ny, i % nx, i / (nx * ny));
          if (estimate(z, path.back()) > 1.e-10)
            path.push_back(z);
        }
        if (estimate(first, path.back()) < 1.e-10 && path.size() > 1)
          path.back() = first;
        else
          path.push_back(first);
        std::reverse(path.begin(), path.end());
        return trim(path, out, cap);
      }
      if (++expanded > budget)
        return -3;
      if ((expanded & 7) == 0 && expired())
        return -1;
      for (int da0 = -1; da0 <= 1; da0++)
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            if (!da0 && !dx && !dy)
              continue;
            if (!coupled && da0 && (dy || dx))
              continue;
            offer(y + dy, x + dx, a + da0, current, src, u.distance);
          }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int sparse_lift11(Scene *s, const Pose *q, int nq, int phase, int k,
                             double weight, int count, double sec, int together,
                             int memo, Pose *out, int cap, double *info) {
  if (s->rows <= 0 || s->cols <= 0 || phase < 1 || phase > 8 || k < 4 ||
      k > 64 || nq < 2 || cap < 2 || !std::isfinite(weight) || sec <= 0)
    return -2;
  for (int i = 0; i < nq; i++)
    if (!q[i].valid())
      return -2;
  mf11::SparseLift x(*s, phase, k, weight, count, sec, together != 0);
  int code = x.visit(q, nq, out, cap, memo != 0);
  info[0] = x.expanded;
  info[1] = x.checks;
  info[2] = x.probed;
  info[3] = x.failed;
  info[4] = x.hitCache;
  return code;
}
