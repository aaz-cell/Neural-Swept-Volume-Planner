// Fixed local endpoints, including the *lift* of yaw. No modulo-2pi jumps.
// Only generates candidates. A separate polynomial proof and audit are
// mandatory.
#ifndef MF11_CUSTOM_ARCS
#include "solid11.cpp"
#endif
namespace mf11 {
struct Lift {
  Scene &s;
#ifdef MF11_CUSTOM_ARCS
  // For one-cell square-grid moves only. End connections and path
  // shortening below always test the original unrounded poses.
  MF11_CUSTOM_ARCS *edges = nullptr;
#endif
  int phase, angles;
  double da, h, weight;
  int budget, expanded = 0, checks = 0, repetitions = 0;
  using Clock = std::chrono::steady_clock;
  Clock::time_point tic = Clock::now();
  double seconds;
  bool coupled;
  bool expired() const {
    return std::chrono::duration<double>(Clock::now() - tic).count() > seconds;
  }
  static constexpr double tau = 6.283185307179586476925286;
  Lift(Scene &sc, int sub, int k, double w, int maxloops, double sec,
       bool mixed)
      : s(sc), phase(sub), angles(k), da(tau / k), h(s.r / sub), weight(w),
        budget(maxloops), seconds(sec), coupled(mixed) {}
  static double T(Pose a, Pose b) {
    double d = (a.p - b.p).norm(), w = std::abs(a.a - b.a);
    return std::max({.2, 1.875 * d / 1.20, 1.875 * w / 1.95,
                     std::sqrt(5.774 * d / 1.5), std::sqrt(5.774 * w / 4.3)});
  }
  bool clear(Pose a, Pose b) {
    checks++;
    return Lattice::check(s, a, b);
  }
  // Minimum feasible duration over the edges actually checked on this DAG.
  // Reuses the certified original consecutive edges as a guaranteed fallback.
  int trim(const std::vector<Pose> &p, Pose *out, int cap) {
    int n = p.size();
    if (n > cap)
      return -2;
    std::vector<int> pre(n, -1);
    std::vector<double> t(n, 0.);
    for (int j = 1; j < n; j++) {
      if (expired())
        return -1;
      t[j] = t[j - 1] + T(p[j - 1], p[j]);
      pre[j] = j - 1;
      std::vector<std::pair<double, int>> stack;
      for (int i = std::max(0, j - 28); i < j - 1; i++) {
        double u = t[i] + T(p[i], p[j]);
        if (u < t[j] - 1.e-9)
          stack.emplace_back(u, i);
      }
      std::sort(stack.begin(), stack.end());
      for (auto [cost, i] : stack)
        if (clear(p[i], p[j])) {
          t[j] = cost;
          pre[j] = i;
          break;
        }
    }
    int m = 0;
    for (int j = n - 1; j != -1; j = pre[j])
      out[m++] = p[j];
    std::reverse(out, out + m);
    return m;
  }
  int search(const Pose *q, int nq, Pose *out, int cap) {
    Pose first = q[0], last = q[nq - 1];
    if (clear(first, last)) {
      out[0] = first;
      out[1] = last;
      return 2;
    }
    V start = s.toLocal(first.p - s.origin.p),
      goal = s.toLocal(last.p - s.origin.p), lo = start, hi = start;
    for (int i = 1; i < nq; i++) {
      auto p = s.toLocal(q[i].p - s.origin.p);
      lo = low(lo, p);
      hi = high(hi, p);
    }
    // The graph is local. A failure says nothing about global path existence.
    double pad = 1. + 2.5 * s.radius;
#ifdef MF11_FLAT
    if (edges && edges->larger)
      pad = 2. + 4. * s.radius;
#endif
    auto i0 = [&](double a) {
      return std::max(0, int(std::floor((a - pad - s.r * .5) / h)));
    };
    auto i1 = [&](double a, int dim) {
      return std::min((dim - 1) * phase,
                      int(std::ceil((a + pad - s.r * .5) / h)));
    };
    int x0 = i0(lo.x), y0 = i0(lo.y), ny = i1(hi.y, s.rows) - y0 + 1,
        nx = i1(hi.x, s.cols) - x0 + 1;
    int a0 = int(std::floor((std::min(first.a, last.a) - s.origin.a) / da)) -
             angles / 2;
    int na = int(std::ceil((std::max(first.a, last.a) - s.origin.a) / da)) +
             angles / 2 - a0 + 1;
#ifdef MF11_FLAT
    if (edges && edges->flat) {
      a0 = 0;
      na = 1;
    }
#endif
    if (nx <= 0 || ny <= 0 || na <= 0 || double(nx) * ny * na > 2500000)
      return -2;
    int size = nx * ny * na;
    std::vector<double> g(size, 1.e30);
    std::vector<int> prev(size, -1);
    std::vector<unsigned char> closed(size, 0);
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
      if (closed[b])
        return;
      auto dst = pos(y, x, a);
      double cost = base + estimate(src, dst);
      if (cost >= g[b] - 1.e-10)
        return;
#ifdef MF11_CUSTOM_ARCS
      if (edges && par >= 0) {
        ++checks;
        if (!edges->allow_step(par / nx % ny + y0, par % nx + x0,
                               par / (nx * ny) + a0, y + y0, x + x0, a + a0,
                               src, dst))
          return;
      } else
#endif
          if (!clear(src, dst))
        return;
      g[b] = cost;
      prev[b] = par;
      Q.emplace(-cost - weight * estimate(dst, last), b);
    };
    // Check the exact source-to-lattice connection. A rounded endpoint is not a
    // legal substitute.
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
      if (closed[current])
        continue;
      int y = current / nx % ny, x = current % nx, a = current / (nx * ny);
      closed[current] = 1;
      auto src = pos(y, x, a);
      if ((src.p - last.p).norm() <= h * 1.85 &&
          std::abs(src.a - last.a) <= 1.55 * da && clear(src, last)) {
        std::vector<Pose> path = {last};
        for (int i = current; i != -1; i = prev[i]) {
          Pose z = pos(i / nx % ny, i % nx, i / (nx * ny));
          if (estimate(z, path.back()) > 1.e-10)
            path.push_back(z);
        }
        if (estimate(first, path.back()) < 1.e-10 && path.size() > 1)
          path.back() = first;
        else
          path.push_back(first);
        std::reverse(path.begin(), path.end());
#ifdef MF11_FLAT
        if (edges && edges->thin) {
          // Compress nearly collinear chains only after checking the
          // replacement.
          std::vector<Pose> support{path.front()};
          for (size_t j = 1; j < path.size();) {
            size_t k = j;
            auto move = path[k] + path[k - 1] * (-1.);
            while (k + 1 < path.size()) {
              auto diff = path[k + 1] + path[k] * (-1.);
              if ((move.p - diff.p).norm() > 1.e-8 ||
                  std::abs(move.a - diff.a) > 1.e-8)
                break;
              ++k;
            }
            if (k != j && !clear(support.back(), path[k]))
              k = j;
            support.push_back(path[k]);
            j = k + 1;
          }
          return trim(support, out, cap);
        }
#endif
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
            offer(y + dy, x + dx, a + da0, current, src, g[current]);
          }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int local_search11(Scene *s, const Pose *q, int nq, int phase, int k,
                              double weight, int count, double sec,
                              int together, Pose *out, int cap, double *info) {
  if (s->rows <= 0 || s->cols <= 0 || phase < 1 || phase > 8 || k < 4 ||
      k > 64 || nq < 2 || cap < 2 || !std::isfinite(weight) || sec <= 0)
    return -2;
  Lift x(*s, phase, k, weight, count, sec, together != 0);
  int code = x.search(q, nq, out, cap);
  info[0] = x.expanded;
  info[1] = x.checks;
  return code;
}
