// Local macro motion proposal for a one-cell crossing. A straight line
// between poses is checked through Lattice::check before the edge can be used.
// The macro is a proposal only. It never certifies a returned polynomial.
#include "quick11.cpp"
namespace mf11 {
struct Bend : Lift {
  using Lift::Lift;
  struct Node {
    double g = 1e30;
    int pred = -2;
    int edge = 0;
    bool closed = false;
  };
  int used = 0, proposed = 0;
  static constexpr double quarter = tau / 4;
  std::array<Pose, 4> arc(Pose p, int dir, int sign) {
    Rot R(p.a);
    auto point = [&](double x, double y, double angle) {
      return Pose{p.p + R({x * sign * s.r, y * dir * sign * s.r}),
                  p.a + angle * dir};
    };
    return {point(.090, 0., 0.), point(.027, -.090, .2),
            point(.090, -.027, quarter - .2), point(0., -.090, quarter)};
  }
  bool turn(Pose a, Pose b, int dir, int sign) {
    ++proposed;
    for (auto z : arc(a, dir, sign)) {
      if (!clear(a, z))
        return false;
      a = z;
    }
    return clear(a, b);
  }
  int solve(Pose start, Pose last, bool shifts, Pose *out, int cap) {
    if (clear(start, last)) {
      out[0] = start;
      out[1] = last;
      return 2;
    }
    const int ny = s.rows, nx = s.cols;
    const double u = (start.a - s.origin.a) / quarter,
                 v = (last.a - s.origin.a) / quarter;
    if (std::abs(u) > 1e6 || std::abs(v) > 1e6)
      return -2;
    int lo = int(std::floor(std::min(u, v))) - 2,
        hi = int(std::ceil(std::max(u, v))) + 2;
    if (double(nx) * ny * (hi - lo + 1) > 5000000)
      return -2;
    auto valid = [&](int y, int x, int a) {
      return x >= 0 && y >= 0 && x < nx && y < ny && a >= lo && a <= hi;
    };
    auto id = [&](int y, int x, int a) { return ((a - lo) * ny + y) * nx + x; };
    auto state = [&](int i) {
      V loc = {(i % nx + .5) * s.r, (i / nx % ny + .5) * s.r};
      return Pose{s.origin.p + s.toWorld(loc),
                  s.origin.a + (lo + i / (nx * ny)) * quarter};
    };
    std::vector<Node> d(nx * ny * (hi - lo + 1));
    auto cost = [&](Pose a, Pose b) {
      return (a.p - b.p).norm() + .64 * std::abs(a.a - b.a);
    };
    std::priority_queue<std::pair<double, int>> q;
    auto relax = [&](int y, int x, int theta, int i, Pose a, double g,
                     int dir) {
      if (!valid(y, x, theta))
        return;
      int j = id(y, x, theta);
      auto &z = d[j];
      if (z.closed)
        return;
      auto b = state(j);
      double tentative = g + cost(a, b);
      if (tentative >= z.g - 1e-9)
        return;
      int sign = 0;
      if (!clear(a, b)) {
        if (!dir || !shifts)
          return;
        tentative += .25;
        if (tentative >= z.g - 1e-9)
          return;
        if (turn(a, b, dir, 1))
          sign = 1;
        else if (turn(a, b, dir, -1))
          sign = -1;
        else
          return;
      }
      z = {tentative, i, sign, false};
      q.push({-tentative - cost(b, last), j});
    };
    V uv = s.toLocal(start.p - s.origin.p);
    if (uv.x < 0 || uv.x > s.r * nx || uv.y < 0 || uv.y > s.r * ny)
      return -2;
    int cx = int(uv.x / s.r), cy = int(uv.y / s.r);
    for (int y = cy - 1; y <= cy + 1; ++y)
      for (int x = cx - 1; x <= cx + 1; ++x)
        relax(y, x, int(std::round(u)), -1, start, 0, 0);
    while (!q.empty()) {
      int i = q.top().second;
      q.pop();
      if (d[i].closed)
        continue;
      d[i].closed = true;
      if (++expanded > budget)
        return -3;
      if ((expanded & 7) == 0 && expired())
        return -1;
      auto cur = state(i);
      if ((cur.p - last.p).norm() <= 2. * s.r &&
          std::abs(cur.a - last.a) <= .5 * quarter && clear(cur, last)) {
        std::vector<Pose> path = {last};
        for (int j = i; j != -1; j = d[j].pred) {
          auto p = state(j);
          if (cost(path.back(), p) > 1e-10)
            path.push_back(p);
          if (d[j].edge) {
            ++used;
            auto from = state(d[j].pred);
            auto knots = arc(from, p.a > from.a ? 1 : -1, d[j].edge);
            path.insert(path.end(), knots.rbegin(), knots.rend());
          }
        }
        if (path.size() > 1 && cost(start, path.back()) < 1e-10)
          path.back() = start;
        else
          path.push_back(start);
        std::reverse(path.begin(), path.end());
        return trim(path, out, cap);
      }
      int x = i % nx, y = i / nx % ny, a = i / (nx * ny) + lo;
      for (int dir : {-1, 1}) {
        relax(y, x + dir, a, i, cur, d[i].g, 0);
        relax(y + dir, x, a, i, cur, d[i].g, 0);
        relax(y, x, a + dir, i, cur, d[i].g, dir);
      }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int bend11(Scene *s, const Pose *q, int shifts, double seconds,
                      int budget, Pose *out, int cap, double *info) {
  if (!s || s->rows <= 0 || s->cols <= 0 || !(s->r > 0) || !q[0].valid() ||
      !q[1].valid() || cap < 2 || seconds <= 0)
    return -2;
  mf11::Bend search(*s, 1, 4, 1., budget, seconds, false);
  int code = search.solve(q[0], q[1], shifts != 0, out, cap);
  info[0] = search.expanded;
  info[1] = search.checks;
  info[2] = search.proposed;
  info[3] = search.used;
  return code;
}
// Small sparse graph used only inside one synthetic elbow neighbourhood.
// The parent query uses the real map and a final continuous-time proof.
extern "C" int elbow11(Scene *scene, const Pose *q, int phase, int k, int limit,
                       Pose *out, int cap, double *info) {
  if (scene->cols > 10 || scene->rows > 10 || phase < 1 || phase > 36 ||
      k < 4 || k > 256 || !q[0].valid() || !q[1].valid() ||
      std::abs(q[0].a) > 20 || std::abs(q[1].a) > 20 || cap < 2)
    return -2;
  mf11::SparseLift solver(*scene, phase, k, 1.35, limit, 120., true);
  int code = solver.visit(q, 2, out, cap, true);
  info[0] = solver.expanded;
  info[1] = solver.checks;
  return code;
}
