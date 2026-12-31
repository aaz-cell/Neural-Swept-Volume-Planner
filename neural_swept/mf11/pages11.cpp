// The same lattice and edge predicate as traverse11. Keep linear node IDs,
// lexicographic tie breaks, floating point arithmetic and backtraces identical.
#include "traverse11.cpp"
#include <memory>
#include <climits>
#include <new>

namespace mf11 {
namespace pages {
constexpr int shift = 4, side = 1 << shift, cells = side * side;

struct Block {
  double cost[cells];
  int from[cells];
  unsigned char closed[cells]{};
  Block() {
    std::fill_n(cost, cells, std::numeric_limits<double>::infinity());
    std::fill_n(from, cells, -1);
  }
};

struct Space {
  const int ny, nx;
  size_t bytes;
  size_t ceiling;
  std::vector<std::unique_ptr<Block>> blocks;
  Space(int h, int w, int levels, size_t limit)
      : ny((h + side - 1) >> shift), nx((w + side - 1) >> shift),
        bytes(size_t(ny) * nx * levels * sizeof(std::unique_ptr<Block>)),
        ceiling(limit) {
    if (bytes > limit)
      throw std::bad_alloc();
    blocks.resize(size_t(ny) * nx * levels);
  }
  static int offset(int y, int x) {
    return ((y & (side - 1)) << shift) | (x & (side - 1));
  }
  Block &at(int y, int x, int a) {
    auto &block = blocks[(a * ny + (y >> shift)) * nx + (x >> shift)];
    if (!block) {
      if (bytes + sizeof(Block) > ceiling)
        throw std::bad_alloc();
      block = std::make_unique<Block>();
      bytes += sizeof(Block);
    }
    return *block;
  }
};

using Clock = std::chrono::steady_clock;
struct Traversal : SolidGraph {
  using SolidGraph::SolidGraph;
  template <class Heuristic>
  int run(int sy, int sx, int gy, int gx, Pose *out, int cap,
          Clock::time_point origin, double seconds, Space &database,
          Heuristic &heuristic) {
    const int start = sy * nc + sx, goal = gy * nc + gx;
    if (start == goal)
      return 0;
    using Entry = std::pair<double, int>;
    std::priority_queue<Entry> heap;
    database.at(sy, sx, 0).cost[Space::offset(sy, sx)] = 0.;
    heap.emplace(0, start);
    const double step = s.r, turn = std::max(.14, .7 * s.radius) * tau / angles;
    while (!heap.empty()) {
      int id = heap.top().second;
      heap.pop();
      const int r = id % area / nc, c = id % nc, a = id / area;
      auto &row = database.at(r, c, a);
      const int idx = Space::offset(r, c);
      if (row.closed[idx])
        continue;
      row.closed[idx] = 1;
      if (id == goal) {
        int n = 0;
        for (int k = id; k != -1;) {
          if (n == cap)
            return -2;
          int y = k % area / nc, x = k % nc, b = k / area;
          out[n++] = pose(y, x, b);
          k = database.at(y, x, b).from[Space::offset(y, x)];
        }
        return n;
      }
      if ((++expanded & 63) == 0 &&
          std::chrono::duration<double>(Clock::now() - origin).count() >
              seconds)
        return -1;
      for (int j = 0; j < (angles == 1 ? 8 : 10); ++j) {
        const int y = r + dy[j], x = c + dx[j];
        if (y < 0 || x < 0 || y >= nr || x >= nc)
          continue;
        const int b = (a + (j == 8) - (j == 9) + angles) % angles;
        auto &near = database.at(y, x, b);
        int pos = Space::offset(y, x);
        if (near.closed[pos])
          continue;
        const double cost =
            row.cost[idx] +
            (j >= 8 ? turn : step * (j >= 4 ? std::sqrt(2.) : 1.));
        if (cost >= near.cost[pos] - 1.e-12)
          continue;
        if (!edge(r, c, a, j))
          continue;
        near.cost[pos] = cost;
        near.from[pos] = id;
        const double estimate =
            heuristic(y, x) + turn * std::min(b, angles - b);
        heap.emplace(-(cost + estimate), b * area + y * nc + x);
      }
    }
    return 0;
  }
  void stats(double *info) const {
    info[0] = expanded;
    info[1] = tested;
    info[2] = prepriced;
    info[3] = trials;
    info[4] = wordcount;
  }
};

bool valid_request(Scene *s, int sy, int sx, int gy, int gx, int k, double yaw,
                   int cap, double limit) {
  return s && s->rows > 0 && s->cols > 0 && s->rows <= 100000 &&
         s->cols <= 100000 && !s->discs && s->origin.a == yaw && k >= 1 &&
         k <= 64 && double(s->rows) * s->cols * k <= INT_MAX &&
         unsigned(sy) < unsigned(s->rows) && unsigned(sx) < unsigned(s->cols) &&
         unsigned(gy) < unsigned(s->rows) && unsigned(gx) < unsigned(s->cols) &&
         std::isfinite(limit) && cap >= 2;
}
} // namespace pages
} // namespace mf11

extern "C" int pages11(Scene *s, int sy, int sx, int gy, int gx, int k,
                       double yaw, int mode, Pose *out, int cap, double limit,
                       double *info, uint64_t memory, double *use) {
  using namespace mf11::pages;
  if (!valid_request(s, sy, sx, gy, gx, k, yaw, cap, limit) || mode != 2 ||
      !out || !info || !use)
    return -2;
  if (limit <= 0.)
    return -1;
  const auto begin = Clock::now();
  try {
    Traversal graph(*s, k, mode);
    if (graph.radius > 31)
      return -2;
    Space database(graph.nr, graph.nc, k, memory);
    auto standard = [&](int y, int x) {
      return s->r * std::hypot(double(gy - y), double(gx - x));
    };
    int n =
        graph.run(sy, sx, gy, gx, out, cap, begin, limit, database, standard);
    graph.stats(info);
    use[0] = double(database.bytes);
    use[1] = double(database.blocks.size() * sizeof(std::unique_ptr<Block>));
    return n;
  } catch (...) {
    return -2;
  }
}
