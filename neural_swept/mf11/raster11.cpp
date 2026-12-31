// Packed swept solid stencils for fine occupancy grids, priced per request.
// No finite centre-line sample is a certificate. An inconclusive edge is
// blocked. The complete candidate still goes through the original independent
// gates.
#include "solid11.cpp"
namespace mf11 {
struct Raster : Lattice {
  struct Entry {
    int dr;
    uint64_t word;
  };
  using Mask = std::vector<Entry>;
  int radius;
  int stride;
  struct Bits {
    bool ready = false;
    int tries = 0;
    Mask list;
  };
  std::vector<uint64_t> bits;
  std::vector<Bits> saved;
  int64_t trials = 0, blocks = 0, wordcount = 0;
  int trigger;
  Raster(Scene &world, int k, double yaw, int skip)
      : Lattice(world, 1, k, yaw),
        radius(int(std::ceil((s.radius + safe + 1.e-6) / s.r + 1.5))),
        stride((s.cols + 63) / 64 + 2), saved(k * 10), trigger(skip) {}
  void setup() {
    if (!bits.empty())
      return;
    bits.assign(stride * nr, ~uint64_t(0));
    for (int i = 0; i < nr; i++) {
      uint64_t *row = &bits[i * stride + 1];
      for (int j = 0; j < nc; j++)
        if (!s.grid[i * nc + j])
          row[j / 64] &= ~(uint64_t(1) << (j % 64));
    }
  }
  // Local coordinates are centred at the lattice source. A separating axis
  // is only tried after a positive, closed-cell separation test at the
  // midpoint.
  bool possible(Pose q, Pose z, V center, int depth = 0) {
    Pose p = (q + z) * .5, delta = (z + q * (-1.)) * .5;
    double e = s.radius * std::abs(delta.a) + delta.p.norm();
    if ((p.p - center).norm() > s.radius + s.r * .708 + safe + e + 1.e-7)
      return true;
    ++s.count.pairs;
    ++s.count.poses;
    s.poly.reset(s.body, p);
    V r{.5 * s.r, .5 * s.r};
    auto hit = s.poly.rect({center - r, center + r});
    if (hit.d < safe)
      return false;
    if (hit.d - e >= safe + 2.e-8)
      return true;
    V n = hit.n;
    double sup = center.dot(n) + .5 * s.r * (std::abs(n.x) + std::abs(n.y));
    double lower = 1.e100;
    for (auto v : s.poly.v) {
      double slope = (delta.p + (v - p.p).left() * delta.a).dot(n);
      lower = std::min(lower, v.dot(n) - sup - std::abs(slope));
    }
    if (lower - .5 * s.radius * delta.a * delta.a >= safe + 2.e-8)
      return true;
    if (depth >= 10)
      return false;
    return possible(q, p, center, depth + 1) &&
           possible(p, z, center, depth + 1);
  }
  void compile(Bits &m, int a, int j) {
    setup();
    ++prepriced;
    m.ready = true;
    Pose p{{0., 0.}, angle0 - s.origin.a + a * tau / angles};
    Pose q{{s.r * dx[j], s.r * dy[j]},
           p.a + ((j == 8) - (j == 9)) * tau / angles};
    for (int i = -radius; i <= radius; i++) {
      uint64_t stencil = 0;
      for (int k = -radius; k <= radius; k++) {
        ++trials;
        if (!possible(p, q, {s.r * k, s.r * i}))
          stencil |= uint64_t(1) << (radius + k);
      }
      if (stencil)
        m.list.push_back({i, stencil});
    }
  }
  bool allow(int r, int c, int a, int j) {
    ++tested;
    Bits &m = saved[a * 10 + j];
    if (!m.ready) {
      if (++m.tries <= trigger)
        return check(s, pose(r, c, a),
                     pose(r + dy[j], c + dx[j], a + (j == 8) - (j == 9)));
      compile(m, a, j);
    }
    const int base = c + 64 - radius;
    for (auto item : m.list) {
      ++wordcount;
      int y = r + item.dr;
      if (y < 0 || y >= nr)
        return false;
      const uint64_t *w = &bits[y * stride + base / 64];
      int q = base % 64;
      uint64_t u = w[0] >> q;
      if (q)
        u |= w[1] << (64 - q);
      if (u & item.word)
        return false;
    }
    return true;
  }
#ifdef MF11_CELL_ROUTE
  template <class Check>
  int by_stencil(Check &predicate, int sy, int sx, int gy, int gx, Pose *out,
                 int limit, double sec){
#else
  int plan(int sy, int sx, int gy, int gx, Pose *out, int limit, double sec) {
#endif
      auto tic = std::chrono::steady_clock::now();
  int start = sy * nc + sx, goal = gy * nc + gx;
  if (start < 0 || goal < 0 || start >= area || goal >= area || start == goal)
    return 0;
  std::vector<double> dist(area *angles,
                           std::numeric_limits<double>::infinity());
  std::vector<int> prev(area *angles, -1);
  std::vector<unsigned char> closed(area *angles);
  std::priority_queue<std::pair<double, int>> queue;
  dist[start] = 0;
  queue.emplace(0, start);
  double h = s.r, turn = std::max(.14, .7 * s.radius) * tau / angles;
  while (!queue.empty()) {
    int i = queue.top().second;
    queue.pop();
    if (closed[i])
      continue;
    closed[i] = 1;
    if (i == goal) {
      int n = 0;
      for (int k = i; k != -1; k = prev[k]) {
        if (n == limit)
          return -2;
        out[n++] = pose(k % area / nc, k % nc, k / area);
      }
      return n;
    }
    if ((++expanded & 63) == 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tic)
                .count() > sec)
      return -1;
    int a = i / area, r = i % area / nc, c = i % nc;
    for (int j = 0; j < (angles == 1 ? 8 : 10); j++) {
      int y = r + dy[j], x = c + dx[j];
      if (y < 0 || x < 0 || y >= nr || x >= nc)
        continue;
      int b = (a + (j == 8) - (j == 9) + angles) % angles;
      int k = b * area + y * nc + x;
      if (closed[k])
        continue;
      double g = dist[i] + (j >= 8 ? turn : h * (j >= 4 ? std::sqrt(2.) : 1.));
      if (g >= dist[k] - 1.e-12)
        continue;
#ifdef MF11_CELL_ROUTE
      if (!predicate.edge(r, c, a, j))
        continue;
#else
        if (!allow(r, c, a, j))
          continue;
#endif
      dist[k] = g;
      prev[k] = i;
      double estimate = h * std::hypot(double(gy - y), double(gx - x)) +
                        turn * std::min(b, angles - b);
      queue.emplace(-(g + estimate), k);
    }
  }
  return 0;
}
}; // namespace mf11
} // namespace mf11
#ifndef MF11_CELL_ROUTE
extern "C" int raster11(Scene *s, int sy, int sx, int gy, int gx, int angles,
                        double yaw, int skip, Pose *out, int limit, double sec,
                        double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->discs || angles < 1 || angles > 64 ||
      s->rows * double(s->cols) * angles > 5e7 || skip < 0)
    return -2;
  Raster g(*s, angles, yaw, skip);
  if (g.radius > 31)
    return -2;
  int n = g.plan(sy, sx, gy, gx, out, limit, sec);
  info[0] = g.expanded;
  info[1] = g.tested;
  info[2] = g.prepriced;
  info[3] = g.trials;
  info[4] = g.wordcount;
  return n;
}
extern "C" int raster_test11(Scene *s, const int *queries, int n, int angles,
                             double yaw, int *result) {
  Raster g(*s, angles, yaw, 0);
  if (g.radius > 31 || s->discs || s->rows < 2 || s->cols < 2)
    return -2;
  for (int i = 0; i < n; i++) {
    int y = queries[4 * i], x = queries[4 * i + 1], a = queries[4 * i + 2],
        j = queries[4 * i + 3];
    if (y < 0 || x < 0 || y >= s->rows || x >= s->cols || a < 0 ||
        a >= angles || j < 0 || j >= 10)
      return -3;
    result[2 * i] = g.allow(y, x, a, j);
    result[2 * i + 1] =
        g.check(*s, g.pose(y, x, a),
                g.pose(y + g.dy[j], x + g.dx[j], a + (j == 8) - (j == 9)));
  }
  return 0;
}

#endif
