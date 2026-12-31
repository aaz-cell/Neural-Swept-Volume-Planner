// A path proposal on the lifted (unwrapped) heading graph. Never certifies
// disconnection. The full periodic outer component test is separate.
#include "strand11.cpp"
#include <unordered_map>
namespace tether {
using namespace strand;
struct Node {
  double d = 1.e30;
  int64_t prev = -1;
  bool seen = false;
};
int anchor(const Graph &g, int y, int x, int a) {
  int bin = (a % g.na + g.na) % g.na;
  if (y < 0 || y >= g.ny)
    return -1;
  int j = bin * g.ny + y;
  for (int i = g.index[j].first; i < g.index[j + 1].first; ++i)
    if (g.r[i].lo <= x && x < g.r[i].hi)
      return i;
  return -1;
}
int solve(const Graph &g, const int *q, int *out, int capacity, double h,
          double r, int limit, int64_t *info) {
  const int ay = q[0], ax = q[1], aa = q[2], by = q[3], bx = q[4], ba = q[5],
            n = g.n;
  const int lo = std::min(aa, ba) - g.na, hi = std::max(aa, ba) + g.na;
  const int start = anchor(g, ay, ax, aa), goal = anchor(g, by, bx, ba);
  if (start < 0 || goal < 0 || g.r[start].root != g.r[goal].root)
    return 0;
  auto id = [&](int idx, int a) { return int64_t(a - lo) * n + idx; };
  auto s = id(start, aa), t = id(goal, ba);
  double w = r * 6.2831853071795864769 / g.na / h;
  using Pair = std::pair<double, int64_t>;
  std::priority_queue<Pair> queue;
  std::unordered_map<int64_t, Node> label;
  label.reserve(65536);
  label[s].d = 0;
  queue.emplace(0., s);
  while (!queue.empty()) {
    auto p = queue.top().second;
    queue.pop();
    auto &v = label.at(p);
    if (v.seen)
      continue;
    v.seen = true;
    if (++info[0] > limit)
      return -2;
    if (p == t) {
      int size = 0;
      for (auto j = t; j >= 0; j = label.at(j).prev) {
        if (size >= capacity)
          return -3;
        out[2 * size] = int(j % n);
        out[2 * size + 1] = int(j / n) + lo;
        size++;
      }
      return size;
    }
    int a = int(p / n) + lo;
    auto word = g.r[p % n];
    for (int da : {0, -1, 1})
      for (int dy : {0, -1, 1}) {
        int b = a + da, y = word.y + dy;
        if (b < lo || b > hi || y < 0 || y >= g.ny || (!da && !dy))
          continue;
        int bin = (b % g.na + g.na) % g.na, j0 = bin * g.ny + y;
        for (int j = g.index[j0].first; j < g.index[j0 + 1].first; j++) {
          auto u = g.r[j];
          if (u.lo > word.hi)
            break;
          int overlap = std::min(u.hi, word.hi) - std::max(u.lo, word.lo);
          if (overlap < 0)
            continue;
          auto key = id(j, b);
          auto &z = label[key];
          info[1]++;
          if (z.seen)
            continue;
          double d = v.d + std::hypot(dy, w * da) *
                               (1. + .05 / ((overlap + .5) * h + .012));
          if (d >= z.d)
            continue;
          z.d = d;
          z.prev = p;
          queue.emplace(-d - std::hypot(y - by, w * (b - ba)), key);
        }
      }
  }
  return -1;
}
} // namespace tether
extern "C" int tether11(const strand::Record *p, int n, int ny, int k,
                        const int *q, int *out, int length, double pitch,
                        double rad, int limit, int64_t *counts) {
  if (!p || !q || !out || !counts || ny < 1 || ny > 100000 || k < 4 ||
      k > 1024 || n < 1 || n > 150000000 || length <= 0 || q[2] < -100000 ||
      q[2] > 100000 || q[5] < -100000 || q[5] > 100000 || limit < 1 ||
      !(pitch > 0 && rad > 0))
    return -4;
  try {
    return tether::solve(strand::Graph(p, n, ny, k), q, out, length, pitch, rad,
                         limit, counts);
  } catch (...) {
    return -5;
  }
}
