// Positive constructive counterpart to fringe11's outer cover. No negative
// answers are used as infeasibility evidence. Each grid row is a union of
// (possibly many) intervals. Every orientation gets a translation mask and
// a continuous turn mask, computed within this request's one deadline.
#include "raster11.cpp"
#include <climits>
#include <stdexcept>
namespace mf11 {
namespace stripes {
constexpr size_t max_runs = 6000000;
using Timer = std::chrono::steady_clock;
struct Late {};
struct Span {
  int lo, hi;
}; // half-open on integer centres
struct Link {
  int y, lo, hi;
};
using Row = std::vector<Span>;
struct Layer {
  std::vector<Span> spans;
  std::vector<size_t> begin;
  size_t offset = 0;
  template <class Fn> void each(int y, int lo, int hi, Fn f) const {
    size_t first = begin[y], last = begin[y + 1];
    while (first < last && spans[first].hi <= lo)
      ++first;
    for (auto i = first; i < last && spans[i].lo < hi; ++i)
      f(offset + i, std::max(lo, spans[i].lo), std::min(hi, spans[i].hi));
  }
  int find(int y, int x) const {
    int ans = -1;
    each(y, x, x + 1, [&](size_t t, int, int) { ans = int(t); });
    return ans;
  }
};
struct Node {
  int y, a, parent = -1, lo = 0, hi = 0;
  int dist = INT_MAX;
  bool closed = false;
};

struct Plane {
  Scene &s;
  const int factor, h, w, k;
  const double pitch;
  Scene pixel;
  Raster raster;
  const Timer::time_point start;
#ifdef MF11_BAND_CORNERS
#include "band_diagonal11.hpp"
#endif
  double budget;
  std::vector<Row> free;
  std::vector<Layer> poses, spin;
  std::vector<Node> cells;
  int64_t tests = 0, parts = 0, intersections = 0, turns = 0, arcs = 0,
          visited = 0;
  size_t nruns = 0;
#ifdef MF11_TRACE_PHASE
  double stamp_cost[2]{}, erode_cost[2]{};
#endif
  Plane(Scene &scene, int scale, int levels, double seconds)
      : s(scene), factor(scale), h(s.rows * factor), w(s.cols * factor),
        k(levels), pitch(s.r / factor),
        pixel(s.body.data(), int(s.body.size()), Pose{}, pitch, 1, 1, 0,
              nullptr, nullptr, 0),
        raster(pixel, k, 0, 0), start(Timer::now()), budget(seconds),
        free(s.rows), poses(k), spin(k) {}
  ~Plane() {
    s.count.poses += pixel.count.poses;
    s.count.pairs += pixel.count.pairs;
  }
  void tick() const {
    if (std::chrono::duration<double>(Timer::now() - start).count() > budget)
      throw Late{};
  }
  std::vector<Link> mask(int a, bool turn) {
    // A pixel is represented by factor*factor closed subcells. The virtual
    // grid is never materialised. Test a single subcell relative to the body.
    const int d = int(std::ceil((s.radius + safe + 1.e-6) / pitch + 1.5));
    if (d > 128)
      throw std::bad_alloc();
    Pose p{{0, 0}, double(a) * Lattice::tau / k},
        q{{0, 0}, double(a + 1) * Lattice::tau / k};
    pixel.poly.reset(pixel.body, p);
    std::vector<Link> links;
    V off{.5 * pitch, .5 * pitch};
    for (int i = -d; i <= d; ++i) {
      int from = d + 1;
      for (int j = -d; j <= d + 1; ++j) {
        V center{pitch * j, pitch * i};
        bool collision = false;
        if (j <= d && center.norm() <= s.radius + safe + .708 * pitch + 1.e-6) {
          ++tests;
          if (turn)
            collision = !raster.possible(p, q, center);
          else {
            ++pixel.count.poses;
            ++pixel.count.pairs;
            collision =
                pixel.poly.rect({center - off, center + off}).d <= safe + 2.e-8;
          }
        }
        if (collision) {
          if (from > d)
            from = j;
        } else if (from <= d) {
          links.push_back({i, from, j});
          from = d + 1;
        }
      }
      tick();
    }
    std::sort(links.begin(), links.end(),
              [](Link u, Link v) { return u.hi - u.lo > v.hi - v.lo; });
    parts += links.size();
    return links;
  }
#ifdef MF11_PHASES
#include "phase11.hpp"
#endif
  void erode(Layer &result, int a, bool turn) {
#ifdef MF11_TRACE_PHASE
    auto measured_start = Timer::now();
#endif
    auto stencil = mask(a, turn);
#ifdef MF11_TRACE_PHASE
    auto separated = Timer::now();
    stamp_cost[turn] +=
        std::chrono::duration<double>(separated - measured_start).count();
#endif
#ifdef MF11_PHASES
    auto table = group_table(stencil, factor);
#endif
    Row cur, tmp;
    result.begin.reserve(h + 1);
    for (int y = 0; y < h; ++y) {
      if (!(y & 31))
        tick();
      result.begin.push_back(result.spans.size());
      cur.clear();
      cur.push_back({0, w});
#ifdef MF11_PHASES
      const auto &row_stencil = table[y % factor];
#else
      const auto &row_stencil = stencil;
#endif
      for (const Link &e : row_stencil) {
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
          // [x+lo, x+hi) must fit inside one free run.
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
      if (nruns > max_runs)
        throw std::bad_alloc();
      result.spans.insert(result.spans.end(), cur.begin(), cur.end());
      if (!turn)
        for (size_t i = 0; i < cur.size(); ++i)
          cells.push_back(Node{y, a});
    }
    result.begin.push_back(result.spans.size());
#ifdef MF11_TRACE_PHASE
    erode_cost[turn] +=
        std::chrono::duration<double>(Timer::now() - separated).count();
#endif
  }
  void build() {
    for (int i = 0; i < s.rows; ++i) {
      int x = -1;
      for (int j = 0; j <= s.cols; ++j) {
        if (j < s.cols && !s.grid[size_t(i) * s.cols + j]) {
          if (x < 0)
            x = j;
        } else if (x >= 0) {
          free[i].push_back({x * factor, j * factor});
          x = -1;
        }
      }
      if (!(i & 63))
        tick();
    }
    for (int a = 0; a < k; ++a) {
      poses[a].offset = cells.size();
      erode(poses[a], a, false);
      if (k > 1)
        erode(spin[a], a, true);
    }
  }
  template <class Callback> void neighbors(int id, Callback visit) {
    const auto &n = cells[id];
    const auto &layer = poses[n.a];
    auto span = layer.spans[id - layer.offset];
    for (int y : {n.y - 1, n.y + 1}) {
      if (y >= 0 && y < h)
        layer.each(y, span.lo, span.hi,
                   [&](int j, int lo, int hi) { visit(j, lo, hi, false); });
#ifdef MF11_BAND_CORNERS
      gaps(y, n, span, layer, visit);
#endif
    }
    if (k > 1) {
      for (int dir : {-1, 1}) {
        int next = (n.a + k + dir) % k;
        const auto &motion = spin[dir < 0 ? next : n.a];
        motion.each(n.y, span.lo, span.hi, [&](int, int lo, int hi) {
          poses[next].each(n.y, lo, hi,
                           [&](int j, int l, int r) { visit(j, l, r, true); });
        });
      }
    }
  }
  Pose position(int y, int x, int a) const {
    V offset{(x + .5) * pitch, (y + .5) * pitch};
    return {s.origin.p + s.toWorld(offset), s.origin.a + Lattice::tau * a / k};
  }
  int path(int sy, int sx, int gy, int gx, Pose *out, int limit) {
    // Cost proxy: count changes of row and turns. This quotient preserves
    // connectivity only, not length, jerk or the original A* tie order.
    int u = poses[0].find(sy, sx), v = poses[0].find(gy, gx);
    if (u < 0 || v < 0)
      return 0;
    using Pair = std::pair<int, int>;
    std::priority_queue<Pair> q;
    q.emplace(0, u);
    cells[u].dist = 0;
    int penalty =
        std::max(1, int(std::round(.7 * s.radius * Lattice::tau / k / pitch)));
#ifdef MF11_BAND_CORNERS
    if (k == 1 && upgraded)
      penalty = 0;
#endif
    if (penalty > 128)
      throw std::bad_alloc();
    while (!q.empty()) {
      if (!(visited & 127))
        tick();
      int i = q.top().second;
      q.pop();
      Node &here = cells[i];
      if (here.closed)
        continue;
      here.closed = true;
      ++visited;
      if (i == v)
        break;
      neighbors(i, [&](int j, int lo, int hi, bool rotate) {
        ++arcs;
        Node &other = cells[j];
        const int proposal = here.dist + (rotate ? penalty : 1);
        if (other.closed || proposal >= other.dist)
          return;
        other.parent = i;
        other.dist = proposal;
        other.lo = lo;
        other.hi = hi;
        int price = proposal + std::abs(other.y - gy) +
                    penalty * std::min(k - other.a, other.a);
        q.emplace(-price, j);
      });
    }
    if (!cells[v].closed)
      return 0;
    // Backtrack, projecting the current x into each nonempty gate. Horizontal
    // motion stays in the free run. At this x the incoming transition exists.
    int count = 0, x = gx;
    for (int i = v; i >= 0; i = cells[i].parent) {
      if (count >= limit)
        return -2;
      const auto &n = cells[i];
      out[count++] = position(n.y, x, n.a);
      int prev = n.parent < 0 ? sx : std::clamp(x, n.lo, n.hi - 1);
      if (prev != x) {
        if (count >= limit)
          return -2;
        out[count++] = position(n.y, prev, n.a);
        x = prev;
      }
      if (n.parent >= 0 && cells[n.parent].a != n.a)
        ++turns;
#ifdef MF11_BAND_CORNERS
      if (n.parent >= 0) {
        const auto &back = cells[n.parent];
        auto run = poses[back.a].spans[n.parent - poses[back.a].offset];
        // The saved x is in the child. Its inverse is identical for a
        // vertical/rotation edge, and one column away for a diagonal.
        x = std::clamp(x, run.lo, run.hi - 1);
      }
#endif
    }
    return count;
  }
  // Deliberately slow independent flood for small-input equivalence tests.
  bool dense(int sy, int sx, int gy, int gx) const {
    if (int64_t(h) * w * k > 2000000)
      throw std::bad_alloc();
    if (poses[0].find(sy, sx) < 0)
      return false;
    const int area = h * w;
    std::vector<unsigned char> seen(area * k);
    seen[sy * w + sx] = 1;
    std::queue<int> q;
    q.push(sy * w + sx);
    while (!q.empty()) {
      int i = q.front();
      q.pop();
      int y = i % area / w, x = i % w, a = i / area;
      if (a == 0 && y == gy && x == gx)
        return true;
      for (int j = 0; j < (k > 1 ? 6 : 4); j++) {
        int r = y + (j == 1) - (j == 0), c = x + (j == 3) - (j == 2),
            b = (a + k + (j == 5) - (j == 4)) % k;
        if (r < 0 || c < 0 || r >= h || c >= w)
          continue;
        int node = b * area + r * w + c;
        if (seen[node] || poses[b].find(r, c) < 0)
          continue;
        if (j >= 4 && spin[j == 4 ? b : a].find(r, c) < 0)
          continue;
        seen[node] = 1;
        q.push(node);
      }
    }
    return false;
  }
};
} // namespace stripes
} // namespace mf11

extern "C" int bands_route11(Scene *s, int sy, int sx, int gy, int gx, int k,
                             double yaw, int factor, Pose *out, int limit,
                             double sec, double *info, int test,
                             double *counts) {
  using namespace mf11::stripes;
  if (!s || s->rows < 2 || s->cols < 2 || s->discs || s->origin.a != yaw ||
      factor < 1 || factor > 7 || factor % 2 == 0 || k < 1 || k > 64 ||
      (k > 1 && k < 4) || limit < 2 || !out || !info || !counts ||
      !std::isfinite(sec) || s->rows > 20000 / factor ||
      s->cols > 20000 / factor || s->r < .01 || s->r > 1. ||
      unsigned(sy) >= unsigned(s->rows) || unsigned(sx) >= unsigned(s->cols) ||
      unsigned(gy) >= unsigned(s->rows) || unsigned(gx) >= unsigned(s->cols))
    return -2;
  if (sec <= 0.)
    return -1;
  try {
    Plane graph(*s, factor, k, sec);
#ifdef MF11_BAND_CORNERS
    graph.upgraded = (test & 2) != 0;
    graph.diagonal = (test & 4) != 0;
#endif
    graph.build();
    const int bias = factor / 2;
    sy = sy * factor + bias;
    sx = sx * factor + bias;
    gy = gy * factor + bias;
    gx = gx * factor + bias;
    int n = graph.path(sy, sx, gy, gx, out, limit);
    if ((test & 1) && n >= 0 && (n > 0) != graph.dense(sy, sx, gy, gx))
      return -3;
    info[0] = double(graph.visited);
    info[1] = double(graph.arcs);
    info[2] = double(k == 1 ? 1 : 2 * k);
    info[3] = double(graph.tests);
    info[4] = 0.;
    counts[0] = double(graph.nruns);
    counts[1] = double(graph.intersections);
    counts[2] = double(graph.parts);
    counts[3] = double(graph.turns);
    return n;
  } catch (const Late &) {
    return -1;
  } catch (...) {
    return -2;
  }
}
