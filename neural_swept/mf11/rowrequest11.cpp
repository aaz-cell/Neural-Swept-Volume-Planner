// MF11.139. Same quotient as phase11. Materialise orientation templates and
// eroded rows only on first access. Use physical (yaw,row,column) order
// rather than allocation order for ties; no change to the priority policy.
#include "phase11.cpp"
#include <deque>
#include <tuple>
namespace mf11::stripes {
struct Band {
  int offset = -1;
  Row r;
  template <class Fn> void each(int lo, int hi, Fn fn) const {
    auto it = std::lower_bound(r.begin(), r.end(), lo,
                               [](Span s, int x) { return s.hi <= x; });
    for (; it != r.end() && it->lo < hi; ++it)
      fn(offset + int(it - r.begin()), std::max(it->lo, lo),
         std::min(it->hi, hi));
  }
  int find(int x) const {
    int id = -1;
    each(x, x + 1, [&](int i, int, int) { id = i; });
    return id;
  }
};

#ifdef MF11_CAP_TRACE
struct RunLimit {
  size_t n;
};
#endif
struct Demand : Plane {
  using Table = std::vector<std::vector<Link>>;
  // Deque references into the discovered state set survive lazy insertion.
  std::deque<Node> labels;
  std::vector<Band> memo;
  std::vector<Table> masks;
  Row tmp;
  int nmasks = 0;
  int nrows = 0;
  Demand(Scene &world, int f, int a, double seconds)
      : Plane(world, f, a, seconds), memo(size_t(k) * 2 * h), masks(k * 2) {
    diagonal = upgraded = true;
    for (int i = 0; i < s.rows; i++) {
      int l = -1;
      for (int j = 0; j <= s.cols; ++j) {
        if (j < s.cols && !s.grid[size_t(i) * s.cols + j]) {
          if (l < 0)
            l = j;
        } else if (l >= 0) {
          free[i].push_back({l * f, j * f});
          l = -1;
        }
      }
      if (!(i & 127))
        tick();
    }
  }
#ifdef MF11_RING
#include "ring11.hpp"
#endif
  const Band &get(int y, int a, bool turn = false) {
    int slot = 2 * a + int(turn);
    Band &result = memo[size_t(slot) * h + y];
    if (result.offset >= 0)
      return result;
    if (!(nrows++ & 63))
      tick();
    Table &table = masks[slot];
    if (table.empty()) {
#ifdef MF11_RING
      table = prepare(a, turn);
#else
      table = group_table(mask(a, turn), factor);
#endif
      ++nmasks;
    }
    auto &cur = result.r;
    result.offset = int(labels.size());
#ifdef MF11_CLIP_TURN
    // Residual cells give fragmented free sets on their own. Retain the
    // intersection with two endpoint layers before applying the remainder.
    // memo is never resized. Recursive calls below create only pose rows.
    if (turn) {
      auto &l = get(y, a).r;
      auto &r = get(y, (a + 1) % k).r;
      size_t i = 0, j = 0;
      while (i < l.size() && j < r.size()) {
        ++intersections;
        int lo = std::max(l[i].lo, r[j].lo), hi = std::min(l[i].hi, r[j].hi);
        if (lo < hi)
          cur.push_back({lo, hi});
        bool il = l[i].hi <= r[j].hi, ir = r[j].hi <= l[i].hi;
        i += il;
        j += ir;
      }
    } else
#endif
      cur.push_back({0, w});
    for (const auto &e : table[y % factor]) {
      if (cur.empty())
        break;
      if (y + e.y < 0 || y + e.y >= h) {
        cur.clear();
        break;
      }
      const auto &line = free[(y + e.y) / factor];
      tmp.clear();
      size_t i = 0, j = 0;
      while (i < cur.size() && j < line.size()) {
        ++intersections;
        int l = line[j].lo - e.lo, r = line[j].hi - e.hi + 1;
        int left = std::max(cur[i].lo, l), right = std::min(cur[i].hi, r);
        if (left < right)
          tmp.push_back({left, right});
        bool advance = cur[i].hi <= r, move = r <= cur[i].hi;
        i += advance;
        j += move;
      }
      cur.swap(tmp);
    }
    nruns += cur.size();
    if (nruns > max_runs) {
#ifdef MF11_CAP_TRACE
      throw RunLimit{nruns};
#else
      throw std::bad_alloc();
#endif
    }
    if (!turn)
      for (size_t j = 0; j < cur.size(); ++j)
        labels.push_back(Node{y, a});
    return result;
  }
  Span interval(int id) {
    auto &n = labels[id];
    const Band &row = get(n.y, n.a);
    return row.r[id - row.offset];
  }
  template <class Fn> void adjacent(int i, Fn visit) {
    const Node &n = labels[i];
    Span z = interval(i);
    for (int y : {n.y - 1, n.y + 1}) {
      if (y < 0 || y >= h)
        continue;
      const auto &row = get(y, n.a);
      row.each(z.lo, z.hi,
               [&](int j, int lo, int hi) { visit(j, lo, hi, false); });
      for (int dx : {-1, 1}) {
        int x = dx < 0 ? z.lo - 1 : z.hi;
        if (x < 0 || x >= w)
          continue;
        int j = row.find(x);
        if (j < 0)
          continue;
        auto t = row.r[j - row.offset];
        if (t.lo < z.hi && z.lo < t.hi)
          continue;
        if (gap_clear(n.y, x - dx, n.a, y - n.y, dx))
          visit(j, x, x + 1, false);
      }
    }
    if (k > 1)
      for (int sign : {-1, 1}) {
        int next = (n.a + sign + k) % k;
        get(n.y, sign < 0 ? next : n.a, true)
            .each(z.lo, z.hi, [&](int, int lo, int hi) {
              get(n.y, next).each(
                  lo, hi, [&](int j, int l, int r) { visit(j, l, r, true); });
            });
      }
  }
  int search(int sy, int sx, int gy, int gx, Pose *out, int limit) {
    const int u = get(sy, 0).find(sx), v = get(gy, 0).find(gx);
    if (u < 0 || v < 0)
      return 0;
    using Item = std::tuple<int, int, int>;
    std::priority_queue<Item> q;
    q.emplace(0, 0, u);
    labels[u].dist = 0;
    const int penalty =
        k == 1
            ? 0
            : std::max(
                  1, int(std::round(.7 * s.radius * Lattice::tau / k / pitch)));
    if (penalty > 128)
      throw std::bad_alloc();
    while (!q.empty()) {
      if (!(visited & 127))
        tick();
      int i = std::get<2>(q.top());
      q.pop();
      Node &n = labels[i];
      if (n.closed)
        continue;
      n.closed = true;
      ++visited;
      if (i == v)
        break;
      adjacent(i, [&](int j, int l, int r, bool rotate) {
        ++arcs;
        Node &other = labels[j];
        const int d = n.dist + (rotate ? penalty : 1);
        if (other.closed || other.dist <= d)
          return;
        other.dist = d;
        other.parent = i;
        other.lo = l;
        other.hi = r;
        int price = d + std::abs(other.y - gy) +
                    penalty * std::min(k - other.a, other.a);
        // In one (angle,row) group lazy indices still increase with x.
        q.emplace(-price, other.a * h + other.y, j);
      });
    }
    if (!labels[v].closed)
      return 0;
    int x = gx, count = 0;
    for (int i = v; i >= 0; i = labels[i].parent) {
      auto &n = labels[i];
      if (count >= limit)
        return -2;
      out[count++] = position(n.y, x, n.a);
      int from = n.parent < 0 ? sx : std::clamp(x, n.lo, n.hi - 1);
      if (from != x) {
        if (count >= limit)
          return -2;
        out[count++] = position(n.y, from, n.a);
        x = from;
      }
      if (n.parent >= 0) {
        if (labels[n.parent].a != n.a)
          ++turns;
        auto z = interval(n.parent);
        x = std::clamp(x, z.lo, z.hi - 1);
      }
    }
    return count;
  }
};
} // namespace mf11::stripes
extern "C" int rowrequest11(Scene *s, int sy, int sx, int gy, int gx, int k,
                            double yaw, int factor, Pose *out, int limit,
                            double sec, double *info, int test,
                            double *counts) {
  using namespace mf11::stripes;
  if (!s || s->rows < 2 || s->cols < 2 || s->discs || s->origin.a != yaw ||
      factor < 1 || factor > 7 || factor % 2 == 0 || k < 1 || k > 64 ||
      (k > 1 && k < 4) || limit < 2 || !out || !info || !counts ||
      !std::isfinite(sec) || test != 6 || s->rows > 20000 / factor ||
      s->cols > 20000 / factor || s->r < .01 || s->r > 1. ||
      unsigned(sy) >= unsigned(s->rows) || unsigned(sx) >= unsigned(s->cols) ||
      unsigned(gy) >= unsigned(s->rows) || unsigned(gx) >= unsigned(s->cols))
    return -2;
  if (sec <= 0.)
    return -1;
  try {
    Demand g(*s, factor, k, sec);
    int b = factor / 2;
    int n = g.search(sy * factor + b, sx * factor + b, gy * factor + b,
                     gx * factor + b, out, limit);
    info[0] = double(g.visited);
    info[1] = double(g.arcs);
    info[2] = double(g.nmasks);
    info[3] = double(g.tests);
    info[4] = double(g.nrows);
    counts[0] = double(g.nruns);
    counts[1] = double(g.intersections);
    counts[2] = double(g.parts);
    counts[3] = double(g.turns);
    return n;
  }
#ifdef MF11_CAP_TRACE
  catch (const RunLimit &c) {
    counts[0] = double(c.n);
    return -2;
  }
#endif
  catch (const Late &) {
    return -1;
  } catch (...) {
    return -2;
  }
}
