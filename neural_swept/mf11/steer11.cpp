// Standalone translation unit. The experimental search augments the existing
// heading lattice with rigid motions that translate and rotate together.
// A finite search only proposes a new path. Verify the result from scratch.
#include "solid11.cpp"
#include <unordered_map>
namespace mf11 {
struct Sweep {
  Scene &s;
  using ID = int64_t;
  static constexpr double tau = 6.28318530717958647693;
  int f, k, ny, nx;
  ID size;
  bool coupled;
  // 25 bits for a local stencil, high bit for inflated "not computed".
  std::vector<unsigned> invalid;
  int tested = 0, computed = 0, expanded = 0;
  struct Link {
    ID parent;
    double score;
  };
  using Item = std::pair<double, ID>;
  struct State {
    std::unordered_map<ID, Link> seen;
    std::priority_queue<Item> queue;
  };
  State tree[2];
  Sweep(Scene &sc, int phase, int angles, bool together)
      : s(sc), f(phase), k(angles), ny((sc.rows - 1) * phase + 1),
        nx((sc.cols - 1) * phase + 1), size(ID(ny) * nx), coupled(together),
        invalid(27 * f * f * k, 1u << 31) {}
  ID key(int y, int x, int a) const {
    return ID((a + k) % k) * size + ID(y) * nx + x;
  }
  Pose at11(int y, int x, int a) const {
    V t{(.5 + x / double(f)) * s.r, (.5 + y / double(f)) * s.r};
    return {s.origin.p + s.toWorld(t), s.origin.a + a * tau / k};
  }
  Pose read(ID id) const { return at11(id % size / nx, id % nx, id / size); }
  unsigned price(int y, int x, int a, int dy, int dx, int da) {
    y %= f;
    x %= f;
    auto &mask = invalid[(((a * f + y) * f + x) * 27) + (dy + 1) * 9 +
                         (dx + 1) * 3 + da + 1];
    if (!(mask >> 31))
      return mask;
    ++computed;
    mask = 0;
    unsigned char grid[11 * 11]{};
    Scene unit(s.body.data(), int(s.body.size()), s.origin, s.r, 11, 11, 0,
               grid, nullptr, 0);
    Pose u = at11(5 * f + y, 5 * f + x, a),
         v = at11(5 * f + y + dy, 5 * f + x + dx, a + da);
    const double e = (s.radius + safe + 1.e-6) / s.r;
    for (int i = -2; i <= 2; i++)
      for (int j = -2; j <= 2; j++) {
        // Each endpoint is in [-0.5,1.5]^2 relative to the base centre.
        // With R + margin < 1 cell, cells beyond +/-2 are unreachable.
        if (i - .5 > std::max(y, y + dy) / double(f) + e ||
            i + .5 < std::min(y, y + dy) / double(f) - e ||
            j - .5 > std::max(x, x + dx) / double(f) + e ||
            j + .5 < std::min(x, x + dx) / double(f) - e)
          continue;
        int id = (i + 5) * 11 + 5 + j;
        grid[id] = 1;
        if (!Lattice::check(unit, u, v))
          mask |= 1u << ((i + 2) * 5 + j + 2);
        grid[id] = 0;
      }
    s.count.pairs += unit.count.pairs;
    s.count.poses += unit.count.poses;
    s.count.splits += unit.count.splits;
    s.count.depth = std::max(s.count.depth, unit.count.depth);
    return mask;
  }
  unsigned obstacles(int y, int x) const {
    unsigned result = 0;
    for (int i = -2; i <= 2; i++)
      for (int j = -2; j <= 2; j++) {
        int a = y / f + i, b = x / f + j;
        if (a < 0 || b < 0 || a >= s.rows || b >= s.cols ||
            s.grid[a * s.cols + b])
          result |= 1u << ((i + 2) * 5 + j + 2);
      }
    return result;
  }
  int path(ID id, Pose *out, int limit) {
    int n = 0;
    for (ID x = id; x >= 0; x = tree[0].seen.at(x).parent) {
      if (n >= limit)
        return -2;
      out[n++] = read(x);
    }
    std::reverse(out, out + n);
    for (ID x = tree[1].seen.at(id).parent; x >= 0;
         x = tree[1].seen.at(x).parent) {
      if (n >= limit)
        return -2;
      out[n++] = read(x);
    }
    return n;
  }
  int route(int sy, int sx, int gy, int gx, double budget, double weight,
            Pose *out, int limit) {
    const auto tic = std::chrono::steady_clock::now();
    int endy[2] = {sy * f, gy * f}, endx[2] = {sx * f, gx * f};
    for (int t = 0; t < 2; t++) {
      ID source = key(endy[t], endx[t], 0);
      tree[t].seen.emplace(source, Link{-1, 0.});
      tree[t].queue.emplace(0., source);
    }
    double del = s.r / f, rot = std::max(.14, .7 * s.radius) * tau / k;
    while (!tree[0].queue.empty() && !tree[1].queue.empty()) {
      if ((expanded & 31) == 0 &&
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tic)
                  .count() > budget)
        return -1;
      if (tree[0].seen.size() + tree[1].seen.size() > 1200000)
        return -2;
      // Prefer to explore a small pocket around one end before the whole map.
      int t = tree[1].seen.size() < tree[0].seen.size();
      auto &here = tree[t];
      auto id = here.queue.top().second;
      here.queue.pop();
      ++expanded;
      const double g = here.seen.at(id).score;
      int y = id % size / nx, x = id % nx, a = id / size;
      unsigned obstacle = obstacles(y, x);
      for (int da = -1; da <= 1; ++da)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            if (!da && !dy && !dx)
              continue;
            if (!coupled && da && (dy || dx))
              continue;
            int yy = y + dy, xx = x + dx, aa = (a + da + k) % k;
            if (yy < 0 || xx < 0 || yy >= ny || xx >= nx)
              continue;
            ID child = key(yy, xx, aa);
            if (here.seen.count(child))
              continue;
            ++tested;
            if (obstacle && (obstacle & price(y, x, a, dy, dx, da)))
              continue;
            double distance = g + del * std::sqrt(double(dy * dy + dx * dx)) +
                              rot * std::abs(da);
            here.seen.emplace(child, Link{id, distance});
            if (tree[1 - t].seen.count(child))
              return path(child, out, limit);
            double h = del * std::hypot(double(yy - endy[1 - t]),
                                        double(xx - endx[1 - t])) +
                       rot * std::min(aa, k - aa);
            here.queue.emplace(-distance - weight * h, child);
          }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int steer11(Scene *s, int sy, int sx, int gy, int gx, int f, int k,
                       int coupled, double seconds, double weight, Pose *out,
                       int limit, double *stats) {
  if (!s->rows || s->discs || s->radius + safe + .00001 >= s->r || f < 2 ||
      f > 32 || k < 4 || k > 256 || sy < 0 || gy < 0 || sx < 0 || gx < 0 ||
      sy >= s->rows || gy >= s->rows || sx >= s->cols || gx >= s->cols)
    return -2;
  Sweep q(*s, f, k, coupled);
  int result = q.route(sy, sx, gy, gx, seconds, weight, out, limit);
  stats[0] = q.expanded;
  stats[1] = q.tested;
  stats[2] = q.computed;
  return result;
}
