// Construct a path hypothesis on a necessary-condition configuration cover.
// This graph may include physically blocked transitions. It never certifies a
// trajectory. Intervals [lo,hi] here are CLOSED, in units of pose-cell pitch.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>
namespace strand {
struct Record {
  int k, y, lo, hi, root;
};
struct Cell {
  int first = 0;
};
static_assert(sizeof(Record) == 5 * sizeof(int));
struct Graph {
  const Record *r;
  int n, ny, na;
  std::vector<Cell> index;
  Graph(const Record *p, int count, int rows, int headings)
      : r(p), n(count), ny(rows), na(headings), index(ny * na + 1) {
    int c = 0;
    for (int i = 0; i < n; i++) {
      if (unsigned(r[i].y) >= unsigned(ny) ||
          unsigned(r[i].k) >= unsigned(na) || r[i].lo < 0 || r[i].hi <= r[i].lo)
        throw 1;
      int b = r[i].k * ny + r[i].y;
      if (b < c - 1)
        throw 1;
      while (c <= b)
        index[c++].first = i;
    }
    while (c <= ny * na)
      index[c++].first = n;
  }
  int find(int y, int x) const {
    if (y < 0 || y >= ny)
      return -1;
    for (int i = index[y].first; i < index[y + 1].first; i++)
      if (r[i].lo <= x && x < r[i].hi)
        return i;
    return -1;
  }
  int build(int sy, int sx, int gy, int gx, int *out, int length, double pitch,
            double rad, int64_t *counts) const {
    int s = find(sy, sx), g = find(gy, gx);
    if (s < 0 || g < 0 || r[s].root != r[g].root)
      return 0;
    using Pair = std::pair<double, int>;
    std::priority_queue<Pair> q;
    q.emplace(0, s);
    double penalty = rad * 6.2831853071795864769 / na / pitch;
    std::vector<double> d(n, 1e30);
    std::vector<int> parent(n, -1);
    std::vector<unsigned char> visited(n);
    d[s] = 0;
    while (!q.empty()) {
      int v = q.top().second;
      q.pop();
      if (visited[v])
        continue;
      visited[v] = 1;
      counts[0]++;
      if (v == g)
        break;
      Record a = r[v];
      for (int z : {0, -1, 1})
        for (int l : {0, -1, 1}) {
          if (!z && !l)
            continue;
          int y = a.y + l;
          if (y < 0 || y >= ny)
            continue;
          int k = (a.k + z + na) % na, b = k * ny + y;
          double base = std::hypot(l, penalty * z);
          for (int j = index[b].first; j < index[b + 1].first; j++) {
            auto u = r[j];
            if (u.lo > a.hi)
              break;
            int width = std::min(a.hi, u.hi) - std::max(a.lo, u.lo);
            if (width < 0 || visited[j])
              continue;
            counts[1]++;
            // A small penalty on a narrow interface discourages needless
            // transitions. Closed cells may still meet at a point.
            double tol = (width + .5) * pitch;
            double cost = d[v] + base * (1. + .05 / (tol + .012));
            if (cost >= d[j])
              continue;
            d[j] = cost;
            parent[j] = v;
            double h = std::hypot(y - gy, penalty * std::min(k, na - k));
            q.emplace(-cost - h, j);
          }
        }
    }
    if (!visited[g])
      return -3;
    int size = 0;
    for (int i = g; i >= 0; i = parent[i]) {
      if (size >= length)
        return -2;
      out[size++] = i;
    }
    std::reverse(out, out + size);
    return size;
  }
};
} // namespace strand
extern "C" int strand11(const strand::Record *p, int n, int ny, int k, int sy,
                        int sx, int gy, int gx, int *out, int length,
                        double pitch, double rad, int64_t *counts) {
  if (!p || !out || !counts || ny < 1 || ny > 100000 || k < 4 || k > 1024 ||
      n < 0 || n > 150000000 || length <= 0 || !(pitch > 0 && rad > 0))
    return -1;
  try {
    strand::Graph g(p, n, ny, k);
    return g.build(sy, sx, gy, gx, out, length, pitch, rad, counts);
  } catch (...) {
    return -1;
  }
}
