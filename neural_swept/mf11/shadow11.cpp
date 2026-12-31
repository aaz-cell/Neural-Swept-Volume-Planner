// Necessary connectivity of the image of a continuously moving inscribed disk.
// Intersect eroded intervals of free subcells. No search decision admits a
// path.
#include "bi11.cpp"
namespace mf11 {
struct Shadow : Twin {
  using Twin::Twin;
  struct Interval {
    int lo, hi, label;
  }; // [lo, hi), with bins indexed by integers
  std::vector<int> parent;
  int root(int x) {
    int u = x;
    while (parent[u] != u)
      u = parent[u];
    while (x != u) {
      int next = parent[x];
      parent[x] = u;
      x = next;
    }
    return u;
  }
  int solve(Pose a, Pose b, int f, int shift, unsigned char *result) {
    if (s.discs || f < 1 || f > 8 || 1LL * f * f * H * W > 50000000 ||
        s.r < .01 || s.r > .4)
      return -1;
    if (shift)
      inscribe();
    if (!useful())
      return -1;
    auto pos = [&](Pose z) {
      return s.toLocal(z.p + Rot(z.a)(mark) - s.origin.p) * (f / s.r);
    };
    V p = pos(a), q = pos(b);
    auto inside = [&](V z) {
      return z.x >= 0 && z.y >= 0 && z.x < f * W && z.y < f * H;
    };
    if (!inside(p) || !inside(q))
      return -1;
    // Width of the forbidden subcell strips for every vertical offset.
    // Conservatively rounded in favour of MORE ways past an obstacle.
    double e = f * extent, e2 = e * e - 1.e-8;
    int last = int(std::ceil(e));
    std::vector<int> trim(last + 1, -1);
    for (int y = 0; y <= last; ++y) {
      int k = -1;
      while (double(k + 1) * (k + 1) + double(y) * y < e2)
        ++k;
      trim[y] = k;
    }
    using List = std::vector<Interval>;
    std::vector<List> empty(H);
    for (int r = 0; r < H; ++r) {
      int x = 0;
      const unsigned char *base = &s.grid[static_cast<int64_t>(r) * W];
      while (x < W) {
        auto start =
            static_cast<const unsigned char *>(std::memchr(base + x, 0, W - x));
        if (!start)
          break;
        int begin = int(start - base);
        auto stop = static_cast<const unsigned char *>(
            std::memchr(start, 1, W - begin));
        int end = stop ? int(stop - base) : W;
        empty[r].push_back({begin * f, end * f, -1});
        x = end + 1;
      }
    }
    List prev, cur, next;
    int source = -1, target = -1;
    for (int y = 0; y < H * f; ++y) {
      cur.clear();
      if (std::min(y + 1, H * f - y) > trim[0])
        cur.push_back({0, W * f, -1});
      for (int j = std::max(0, (y - last) / f);
           j <= std::min(H - 1, (y + last) / f) && !cur.empty(); ++j) {
        int vertical = std::max({0, j * f - y, y + 1 - (j + 1) * f});
        if (vertical > last || trim[vertical] < 0)
          continue;
        int gap = trim[vertical];
        next.clear();
        const auto &z = empty[j];
        size_t m = 0, n = 0;
        while (m < cur.size() && n < z.size()) {
          ++comparisons;
          int lo = std::max(cur[m].lo, z[n].lo + gap);
          int hi = std::min(cur[m].hi, z[n].hi - gap);
          if (lo < hi)
            next.push_back({lo, hi, -1});
          int end = cur[m].hi, other = z[n].hi - gap;
          if (end <= other)
            ++m;
          if (other <= end)
            ++n;
        }
        cur.swap(next);
      }
      for (auto &v : cur) {
        v.label = int(parent.size());
        parent.push_back(v.label);
        reached += v.hi - v.lo;
        if (result)
          std::fill(result + int64_t(y) * W * f + v.lo,
                    result + int64_t(y) * W * f + v.hi, 1);
        if (int(p.y) == y && p.x >= v.lo && p.x < v.hi)
          source = v.label;
        if (int(q.y) == y && q.x >= v.lo && q.x < v.hi)
          target = v.label;
      }
      // Touching diagonal neighbours remain connected.
      size_t l = 0, r = 0;
      while (l < cur.size() && r < prev.size()) {
        int right = cur[l].hi, last_end = prev[r].hi;
        if (cur[l].lo <= last_end && prev[r].lo <= right) {
          ++edges;
          int i = root(cur[l].label), j = root(prev[r].label);
          if (i != j)
            parent[std::max(i, j)] = std::min(i, j);
        }
        if (right <= last_end)
          ++l;
        if (last_end <= right)
          ++r;
      }
      // A path is inconclusive, and nothing more needs to be explored.
      if (!result && source >= 0 && target >= 0 && root(source) == root(target))
        return 1;
      prev.swap(cur);
    }
    return source >= 0 && target >= 0 && root(source) == root(target);
  }
};
} // namespace mf11
extern "C" int shadow11(Scene *s, const Pose *q, int f, int shift, double *info,
                        unsigned char *out) {
  try {
    mf11::Shadow g(*s);
    int code = g.solve(q[0], q[1], f, shift, out);
    info[0] = g.rad;
    info[1] = g.extent;
    info[2] = g.reached;
    info[3] = g.edges;
    info[4] = g.comparisons;
    info[5] = g.parent.size();
    info[6] = g.mark.x;
    info[7] = g.mark.y;
    return code;
  } catch (...) {
    return -1;
  }
}
