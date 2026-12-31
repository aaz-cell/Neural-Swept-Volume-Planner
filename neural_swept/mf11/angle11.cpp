// Position projections of the *same* turn graph. Every accepted graph edge
// must use its concrete heading's continuous mask. No learned collision gate.
#include "solid11.cpp"
namespace mf11 {
struct AngleWave : Lattice {
  using Clock = std::chrono::steady_clock;
  static constexpr int INF = 1000000000;
  static constexpr unsigned none = 1u << 31;
  static constexpr int ring = 64;
  unsigned conflict[10][8];
  std::vector<uint32_t> neighborhoods;
  int rotcost, lifted = 0, first = 0, fail_step = -1, retries = 0,
               axis_nodes = 0, project_nodes = 0, heading_nodes = 0;
  Clock::time_point tick;
  double limit;
  AngleWave(Scene &s, double sec)
      : Lattice(s, 1, 8, s.origin.a), neighborhoods(area, none), limit(sec) {
    tick = Clock::now();
    rotcost =
        int(std::round(12. * std::max(.14, .7 * s.radius) * tau / (8 * s.r)));
    for (auto &row : conflict)
      for (auto &v : row)
        v = none;
  }
  bool cancelled() const {
    return std::chrono::duration<double>(Clock::now() - tick).count() > limit;
  }
  using Path = std::vector<std::pair<int, int>>;
  unsigned mask(int mov, int a) {
    auto &value = conflict[mov][a];
    if (value != none)
      return value;
    value = 0;
    for (auto [i, j] : price(a, mov, 0, 0).cells)
      value |= 1u << (5 * (i + 2) + j + 2);
    return value;
  }
  unsigned neighborhood(int u) {
    auto &z = neighborhoods[u];
    if (z != none)
      return z;
    int y = u / nc, x = u % nc;
    z = 0;
    if (x >= 2 && y >= 2 && x + 2 < nc && y + 2 < nr) {
      for (int i = 0; i < 5; ++i) {
        auto m = &s.grid[u + (i - 2) * nc - 2];
        z |= (m[0] | (m[1] << 1) | (m[2] << 2) | (m[3] << 3) | (m[4] << 4))
             << (5 * i);
      }
    } else {
      for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 5; ++i) {
          int r = y + j - 2, c = x + i - 2;
          if (r < 0 || r >= nr || c < 0 || c >= nc || s.grid[r * nc + c])
            z |= 1u << (5 * j + i);
        }
    }
    return z;
  }
  bool legal(int pos, int a, int j) {
    ++tested;
    return !(neighborhood(pos) & mask(j, a));
  }
  bool possible(int pos, int j) {
    for (int a = 0; a < 8; ++a)
      if (legal(pos, a, j))
        return true;
    return false;
  }
  int movement(int a, int b) const {
    for (int j = 0; j < 8; ++j)
      if (a / nc + dy[j] == b / nc && a % nc + dx[j] == b % nc)
        return j;
    return -1;
  }
  // For a fixed projected path minimize unit turns. Any optimal local turn
  // subsequence is simple on the eight-cycle, hence monotone with <=7 edges.
  bool orient(Path &path) {
    using Row = std::array<int, 8>;
    std::vector<Row> shift(path.size());
    Row cost, next;
    cost.fill(INF);
    cost[0] = 0;
    for (int i = 0; i < int(path.size()); ++i) {
      int p = path[i].first;
      next = cost;
      shift[i].fill(0);
      for (int a = 0; a < 8; ++a)
        if (cost[a] < INF) {
          for (int sign : {-1, 1})
            for (int k = 1; k < 8; ++k) {
              int old = (a + sign * (k - 1) + 8) % 8;
              if (!legal(p, old, sign == 1 ? 8 : 9))
                break;
              int value = (old + 8 + sign) % 8;
              if (next[value] > cost[a] + k) {
                next[value] = cost[a] + k;
                shift[i][value] = sign * k;
              }
            }
        }
      if (i + 1 < int(path.size())) {
        int d = movement(p, path[i + 1].first);
        if (d < 0)
          return false;
        for (int a = 0; a < 8; ++a)
          if (next[a] < INF && !legal(p, a, d))
            next[a] = INF;
      } else
        for (int j = 1; j < 8; ++j)
          next[j] = INF;
      cost = next;
      if (*std::min_element(cost.begin(), cost.end()) == INF) {
        fail_step = i;
        return false;
      }
    }
    Path answer;
    int a = 0;
    for (int i = int(path.size()) - 1; i >= 0; --i) {
      int p = path[i].first;
      answer.emplace_back(p, a);
      int k = shift[i][a];
      for (int j = 0; j < std::abs(k); ++j) {
        a = (a + 8 - (k > 0 ? 1 : -1)) % 8;
        answer.emplace_back(p, a);
      }
    }
    if (a != 0 || answer.size() != path.size() + size_t(cost[0]))
      return false;
    std::reverse(answer.begin(), answer.end());
    path.swap(answer);
    return true;
  }
  // 0=fixed, 1=union of heading projections, 2=full graph.
  // Quantized cost units: cardinal 12, diagonal 17. Consistent octile
  // potential plus unavoidable turns. Entries are at most 2*max(17,rotcost)
  // ahead, strictly less than 64. Discard stale entries when their node is
  // closed.
  template <bool Heap = false>
  int astar(int src, int dst, Path &path, int kind) {
    const int states = area * (kind == 2 ? 8 : 1);
    path.clear();
    std::vector<int> parent(states, -1), distance(states, INF);
    std::vector<unsigned char> closed(states);
    std::array<std::vector<int>, ring> buckets;
    std::priority_queue<std::array<int, 3>> heap;
    int serial = 0;
    auto enqueue = [&](int key, int v) {
      if constexpr (Heap)
        heap.push({-key, serial++, v});
      else
        buckets[key % ring].push_back(v);
    };
    int gx = dst % nc, gy = dst / nc;
    auto h = [&](int x, int y, int a) {
      int u = std::abs(x - gx), v = std::abs(y - gy);
      return std::max(u, v) * 12 + std::min(u, v) * 5 +
             rotcost * std::min(a, 8 - a);
    };
    int f = h(src % nc, src / nc, 0), open = 1;
    enqueue(f, src);
    distance[src] = 0;
    int touched = 0;
    while (open) {
      int v;
      if constexpr (Heap) {
        f = -heap.top()[0];
        v = heap.top()[2];
        heap.pop();
      } else {
        auto &bucket = buckets[f % ring];
        if (bucket.empty()) {
          ++f;
          continue;
        }
        v = bucket.back();
        bucket.pop_back();
      }
      --open;
      if (closed[v])
        continue;
      int u = v % area, a = v / area, x = u % nc, y = u / nc;
      if (distance[v] + h(x, y, a) != f)
        return -3;
      if (v == dst) {
        for (; v >= 0; v = parent[v])
          path.emplace_back(v % area, v / area);
        std::reverse(path.begin(), path.end());
        return distance[dst] + 1;
      }
      closed[v] = 1;
      ++expanded;
      ++touched;
      if (kind == 0)
        ++axis_nodes;
      else if (kind == 1)
        ++project_nodes;
      else
        ++heading_nodes;
      if ((touched & 511) == 0 && cancelled())
        return -1;
      int pref = parent[v] < 0 ? -1 : movement(parent[v] % area, u);
      int maxj = kind == 2 ? 10 : 8;
      // On equal f use stack order to continue straight when possible.
      for (int t = 0; t < maxj + (pref != -1); ++t) {
        int j = t == maxj ? pref : t;
        if (t == pref)
          continue;
        int xx = x + dx[j], yy = y + dy[j];
        if (xx < 0 || xx >= nc || yy < 0 || yy >= nr)
          continue;
        int b = (a + 8 + (j == 8) - (j == 9)) % 8;
        int w = b * area + yy * nc + xx;
        int g = distance[v] + (j < 4 ? 12 : j < 8 ? 17 : rotcost);
        if (closed[w] || g >= distance[w])
          continue;
        if (!(kind == 1 ? possible(u, j) : legal(u, a, j)))
          continue;
        int key = g + h(xx, yy, b);
        if (key < f || key >= f + ring)
          return -3;
        parent[w] = v;
        distance[w] = g;
        enqueue(key, w);
        ++open;
      }
    }
    return 0;
  }
  int route(int src, int dst, int mode, Pose *out, int capacity, double *info) {
    if (!use_stencils || rotcost <= 0 || 2 * rotcost >= ring)
      return -2;
    int result = 0;
    Path path;
    if (mode == 0 || mode == 1 || mode == 4) {
      result =
          mode == 4 ? astar<true>(src, dst, path, 0) : astar(src, dst, path, 0);
      if (result > 0)
        first = 1;
    }
    if (result == 0 && (mode == 1 || mode == 2)) {
      result = astar(src, dst, path, 1);
      if (result <= 0)
        return result;
      if (orient(path))
        lifted = 1;
      else {
        ++retries;
        result = 0;
      }
    }
    if (!result)
      result =
          mode == 4 ? astar<true>(src, dst, path, 2) : astar(src, dst, path, 2);
    if (result <= 0)
      return result;
    if (int(path.size()) > capacity)
      return -2;
    int cost = 0;
    for (int i = 0; i < int(path.size()); ++i) {
      auto [u, a] = path[i];
      if (i) {
        auto [v, b] = path[i - 1];
        int j = movement(v, u);
        if (u == v) {
          j = a == (b + 1) % 8 ? 8 : a == (b + 7) % 8 ? 9 : -1;
        } else if (a != b)
          return -3;
        if (j < 0 || !legal(v, b, j))
          return -3;
        cost += j < 4 ? 12 : j < 8 ? 17 : rotcost;
      }
      out[i] = pose(u / nc, u % nc, a);
    }
    if (path.front() != std::make_pair(src, 0) ||
        path.back() != std::make_pair(dst, 0))
      return -3;
    info[9] = cost;
    return int(path.size());
  }
};
} // namespace mf11
extern "C" int angle11(Scene *s, int sy, int sx, int gy, int gx, int mode,
                       Pose *out, int capacity, double sec, double *info) {
  if (!s || s->discs || s->r < .4 || s->radius + safe + 1.e-6 >= 1.5 * s->r ||
      s->rows <= 0 || s->cols <= 0 || double(s->rows) * s->cols > 6.e6 ||
      sy < 0 || gy < 0 || sy >= s->rows || gy >= s->rows || sx < 0 || gx < 0 ||
      sx >= s->cols || gx >= s->cols || mode < 0 || mode > 4)
    return -2;
  AngleWave h(*s, sec);
  int r =
      h.route(sy * s->cols + sx, gy * s->cols + gx, mode, out, capacity, info);
  info[0] = h.expanded;
  info[1] = h.tested;
  info[2] = h.prepriced;
  info[3] = h.first;
  info[4] = h.lifted;
  info[5] = h.retries;
  info[6] = h.axis_nodes;
  info[7] = h.project_nodes;
  info[8] = h.heading_nodes;
  info[10] = h.fail_step;
  return r;
}
// Test-only explicit sparse graph. Use Lattice's original unpacked predicate
// and a separate shortest-path reference to catch indexing/cost/phase errors.
extern "C" int angle_edges11(Scene *s, uint8_t *out) {
  if (s->rows > 64 || s->cols > 64 || s->discs)
    return -2;
  Lattice h(*s, 1, 8, s->origin.a);
  if (!h.use_stencils)
    return -2;
  for (int a = 0; a < 8; ++a)
    for (int i = 0; i < s->rows; ++i)
      for (int j = 0; j < s->cols; ++j)
        for (int d = 0; d < 10; ++d) {
          int y = i + Lattice::dy[d], x = j + Lattice::dx[d];
          *out++ = x >= 0 && x < s->cols && y >= 0 && y < s->rows &&
                   h.allows(i, j, a, d);
        }
  return 0;
}
