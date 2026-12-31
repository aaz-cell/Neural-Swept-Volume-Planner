// Independent rasterization of exactly the same outer approximation as
// overgrid11. Intersect shifted intervals of empty cells before joining levels.
#include "overgrid11.cpp"
namespace overgrid {
struct Arc {
  int start, end;
};
struct Sparse : Levels {
  std::vector<std::vector<Arc>> free_runs;
  int factor;
  explicit Sparse(const unsigned char *m, int h, int w, int f)
      : Levels(h * f, w * f), free_runs(h), factor(f) {
    for (int y = 0; y < h; y++) {
      int start = -1;
      for (int x = 0; x <= w; ++x) {
        if (x < w && !m[size_t(y) * w + x]) {
          if (start == -1)
            start = x;
        } else if (start >= 0) {
          free_runs[y].push_back({start * f, x * f});
          start = -1;
        }
      }
    }
  }
  Cuts add(const std::vector<Link> &stamp, int yaw) {
    Cuts index(H + 1);
    std::vector<Arc> before, after;
    for (int y = 0; y < H; y++) {
      index[y] = static_cast<int>(runs.size());
      before = free_runs[y / factor];
      for (const auto &e : stamp) {
        if (before.empty())
          break;
        int row = y + e.y;
        if (row < 0 || row >= H) {
          before.clear();
          break;
        }
        const auto &target = free_runs[row / factor];
        after.clear();
        // For every [x+e.a, x+e.b) the full shifted run must be
        // contained in one free interval [l,h), including the last pixel.
        size_t i = 0, j = 0;
        while (i < before.size() && j < target.size()) {
          int a = target[j].start - e.a, b = target[j].end - e.b + 1;
          int left = std::max(before[i].start, a),
              right = std::min(before[i].end, b);
          if (left < right)
            after.push_back({left, right});
          bool first = before[i].end <= b, last = b <= before[i].end;
          i += first;
          j += last;
        }
        before.swap(after);
      }
      for (auto v : before)
        runs.push_back({yaw, y, v.start, v.end, int(runs.size())});
      if (y > 0)
        merge_rows(index[y - 1], index[y], index[y], int(runs.size()));
    }
    index[H] = int(runs.size());
    return index;
  }
};
int compressed(const double *b, int n, const unsigned char *m, int H, int W,
               double cell, int f, int k, int *out, int cap, Int *info) {
  if (n < 3 || !b || !m || !out || !info || cap < 1 || cap > 150000000 ||
      H <= 0 || W <= 0 || cell < .01 || cell > .15 || f < 1 || f > 16 ||
      k < 8 || k > 1024 || H > 20000 || W > 20000)
    throw Invalid{};
  Sparse graph(m, H, W, f);
  auto size = mul(exact(cell), 1, f);
  Levels::Cuts first, last;
  info[0] = grid;
  info[1] = 0;
  for (int a = 0; a < k; ++a) {
    auto index = graph.add(stencil(b, n, k, a, size, info), a);
    if (!a)
      first = index;
    else
      graph.adjacent(index, last);
    last.swap(index);
    if (graph.runs.size() > size_t(cap))
      return -2;
  }
  graph.adjacent(last, first);
  int count = graph.runs.size();
  for (int i = 0; i < count; ++i) {
    const auto &rec = graph.runs[i];
    out[5 * i] = rec.yaw;
    out[5 * i + 1] = rec.y;
    out[5 * i + 2] = rec.start;
    out[5 * i + 3] = rec.end;
    out[5 * i + 4] = graph.find(i);
  }
  return count;
}
} // namespace overgrid
extern "C" int fringe11(const double *b, int n, const unsigned char *m, int H,
                        int W, double r, int f, int k, int *out, int cap,
                        proof::Int *info) {
  try {
    return overgrid::compressed(b, n, m, H, W, r, f, k, out, cap, info);
  } catch (...) {
    return -1;
  }
}
