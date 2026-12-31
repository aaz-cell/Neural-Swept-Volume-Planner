// Raster of an *outer* approximation to the continuous free configuration
// space. Only disconnection is informative. Every pose cell is closed.
#include "outer_int11.cpp"
#include <numeric>
namespace overgrid {
using namespace contrary;
struct Link {
  int y, a, b;
};
struct Summary {
  int yaw, y, start, end, component;
};
struct Levels {
  int H, W;
  std::vector<Summary> runs;
  using Cuts = std::vector<int>;
  explicit Levels(int rows, int cols) : H(rows), W(cols) {}
  int find(int i) {
    int g = i;
    while (runs[g].component != g)
      g = runs[g].component;
    while (i != g) {
      int t = runs[i].component;
      runs[i].component = g;
      i = t;
    }
    return g;
  }
  void merge_rows(int begin, int end, int first, int last) {
    int a = begin, b = first;
    // Half-open runs overlap as closed position boxes if endpoints touch.
    while (a < end && b < last) {
      int x = runs[a].end, y = runs[b].end;
      if (x >= runs[b].start && y >= runs[a].start) {
        int i = find(a), j = find(b);
        if (i != j)
          runs[max(i, j)].component = min(i, j);
      }
      if (x <= y)
        ++a;
      if (y <= x)
        ++b;
    }
  }
  void adjacent(const Cuts &a, const Cuts &b) {
    for (int r = 0; r < H; ++r)
      for (int t = max(0, r - 1); t <= min(H - 1, r + 1); ++t)
        merge_rows(a[r], a[r + 1], b[t], b[t + 1]);
  }
  Cuts add(const std::vector<int> &prefix, const std::vector<Link> &stamp,
           int yaw) {
    Cuts index(H + 1);
    for (int y = 0; y < H; y++) {
      index[y] = int(runs.size());
      int prev = -1;
      for (int x = 0; x < W; ++x) {
        auto ok = [&]() {
          if (prefix[y * (W + 1) + x + 1] != prefix[y * (W + 1) + x])
            return false;
          for (const auto &e : stamp) {
            int row = y + e.y, lo = x + e.a, hi = x + e.b;
            if (row < 0 || row >= H || lo < 0 || hi > W)
              return false;
            int start = row * (W + 1);
            if (prefix[start + hi] != prefix[start + lo])
              return false;
          }
          return true;
        };
        if (ok()) {
          if (prev == -1)
            prev = x;
        } else if (prev >= 0) {
          runs.push_back({yaw, y, prev, x, int(runs.size())});
          prev = -1;
        }
      }
      if (prev >= 0)
        runs.push_back({yaw, y, prev, W, int(runs.size())});
      if (y > 0)
        merge_rows(index[y - 1], index[y], index[y], int(runs.size()));
    }
    index[H] = int(runs.size());
    return index;
  }
};
std::vector<Link> stencil(const double *b, int n, int k, int a, A h, Int *info,
                          int radius_limit = 256) {
  Rep rep(b, n, 0, 0, mul(A(HALF_PI, HALF_PI + 1), 4 * a, k));
  // Rounding h outward and each effective obstacle inward preserves candidates.
  Int arc = up(Big(rep.reach) * 2 * (HALF_PI + 1), q * k);
  Int span = up(sqrt_up(2 * sq(h.h)), 2 * scale);
  Int margin = target - span - up(arc, scale) - eps - rep.delta - 2;
  if (h.l <= 0 || margin <= 0)
    throw Invalid{};
  int d = int(up(rep.reach + q / 10, h.l)) + 2;
  if (d > radius_limit || radius_limit > 1024)
    throw Invalid{};
  info[0] = min(info[0], margin);
  std::vector<Int> low, high;
  for (int i = -d; i <= d; ++i) {
    low.push_back(up(mul(h, 2 * i - 1, 2).h, scale));
    high.push_back(down(mul(h, 2 * i + 1, 2).l, scale));
    if (low.back() >= high.back())
      throw Invalid{};
  }
  std::vector<Link> parts;
  for (int y = 0; y <= 2 * d; ++y) {
    int first = -1;
    for (int x = 0; x <= 2 * d; ++x) {
      bool hit =
          !clear(rep.poly, {low[x], low[y]}, {high[x], high[y]}, margin, false);
      if (hit) {
        if (first < 0)
          first = x;
      } else if (first >= 0) {
        parts.push_back({y - d, first - d, x - d});
        first = -1;
      }
    }
    if (first >= 0)
      parts.push_back({y - d, first - d, d + 1});
  }
  info[1] += parts.size();
  // Test central slices first. Any single hit invalidates the closed box.
  std::sort(parts.begin(), parts.end(),
            [](auto l, auto r) { return std::abs(l.y) < std::abs(r.y); });
  return parts;
}
int space(const double *b, int n, const unsigned char *m, int H, int W,
          double cell, int f, int k, int *out, int cap, Int *info) {
  if (n <= 2 || H <= 0 || W <= 0 || cell < .01 || cell > .15 || f < 1 ||
      f > 16 || k < 8 || k > 512 || H > 20000 || W > 20000 ||
      1LL * H * W * f * f > 80000000)
    throw Invalid{};
  // Caller certifies that the reference point is strictly within delta of
  // material. Hence cells in occupied pixels cannot contain a feasible centre.
  int h = H * f, w = W * f;
  std::vector<int> prefix((w + 1) * h);
  for (int y = 0; y < h; ++y) {
    int off = y * (w + 1);
    for (int x = 0; x < w; ++x)
      prefix[off + x + 1] = prefix[off + x] + (m[y / f * W + x / f] != 0);
  }
  Levels g(h, w);
  auto size = mul(exact(cell), 1, f);
  Levels::Cuts first, last;
  info[0] = grid;
  info[1] = 0;
  for (int a = 0; a < k; ++a) {
    auto links = stencil(b, n, k, a, size, info);
    auto index = g.add(prefix, links, a);
    if (!a)
      first = index;
    else
      g.adjacent(index, last);
    last.swap(index);
    if (int(g.runs.size()) > cap)
      return -2;
  }
  g.adjacent(last, first);
  int nr = int(g.runs.size());
  for (int i = 0; i < nr; ++i) {
    auto rec = g.runs[i];
    out[5 * i] = rec.yaw;
    out[5 * i + 1] = rec.y;
    out[5 * i + 2] = rec.start;
    out[5 * i + 3] = rec.end;
    out[5 * i + 4] = g.find(i);
  }
  return nr;
}
} // namespace overgrid
extern "C" int overgrid11(const double *b, int n, const unsigned char *m, int H,
                          int W, double r, int f, int k, int *out, int cap,
                          proof::Int *info) {
  try {
    return overgrid::space(b, n, m, H, W, r, f, k, out, cap, info);
  } catch (...) {
    return -1;
  }
}
