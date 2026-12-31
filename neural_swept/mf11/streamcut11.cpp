// Stream the closed outer graph in heading order. No route can be released by
// this code.
#include "overgrid11.cpp"
namespace rolling {
using namespace overgrid;
struct Run {
  int a, b;
};
using Bands = std::vector<std::vector<Run>>;
using Strips = std::vector<Link>;
int quotient(int n, int d) { return n >= 0 ? n / d : -1 - ((-n - 1) / d); }
struct Cut : Levels {
  int factor, height, nt;
  const int *terminals;
  Bands free;
  Cuts first, prev;
  std::vector<char> located;
  std::vector<int> renumber;
  Cut(int h, int w, const unsigned char *m, int f, int count, const int *ends)
      : Levels(h * f, w * f), factor(f), height(h), nt(count), terminals(ends),
        free(h), located(count, 0) {
    for (int i = 0; i < count; i++)
      runs.push_back({-1, -1, -1, -1, i});
    for (int y = 0; y < h; y++) {
      int start = -1;
      for (int x = 0; x <= w; ++x) {
        if (x < w && !m[size_t(y) * w + x]) {
          if (start < 0)
            start = x;
        } else if (start >= 0) {
          free[y].push_back({start * f, x * f});
          start = -1;
        }
      }
    }
  }
  // Keep holes in nonconvex masks. Only integer offsets from the same
  // original obstacle row may merge, by union with no added offset.
  std::vector<Strips> layout(const Strips &src) {
    std::vector<Strips> all(factor);
    Strips temp;
    for (int p = 0; p < factor; p++) {
      auto &out = all[p];
      temp.clear();
      for (Link t : src)
        temp.push_back({quotient(t.y + p, factor), t.a, t.b});
      std::sort(temp.begin(), temp.end(), [](auto a, auto b) {
        return a.y == b.y ? a.a < b.a : a.y < b.y;
      });
      for (auto t : temp) {
        if (out.empty() || out.back().y != t.y || out.back().b < t.a)
          out.push_back(t);
        else
          out.back().b = std::max(out.back().b, t.b);
      }
      std::sort(out.begin(), out.end(),
                [](auto a, auto b) { return a.b - a.a > b.b - b.a; });
    }
    return all;
  }
  Cuts sweep(const Strips &src, int a) {
    auto masks = layout(src);
    Cuts next(H + 1);
    std::vector<Run> before, after;
    for (int y = 0; y < H; y++) {
      next[y] = int(runs.size());
      int v = y / factor;
      before = free[v];
      for (auto e : masks[y % factor]) {
        if (before.empty())
          break;
        int u = v + e.y;
        if (u < 0 || u >= height) {
          before.clear();
          break;
        }
        const auto &dest = free[u];
        after.clear();
        for (size_t i = 0, j = 0; i < before.size() && j < dest.size();) {
          int l = std::max(before[i].a, dest[j].a - e.a);
          int b = dest[j].b - e.b + 1;
          int r = std::min(before[i].b, b);
          if (l < r)
            after.push_back({l, r});
          bool left = before[i].b <= b, right = before[i].b >= b;
          i += left;
          j += right;
        }
        before.swap(after);
      }
      for (auto r : before)
        runs.push_back({a, y, r.a, r.b, (int)runs.size()});
      if (runs.size() > 100000000)
        throw Invalid{};
      if (y > 0)
        merge_rows(next[y - 1], next[y], next[y], (int)runs.size());
    }
    next[H] = (int)runs.size();
    for (int i = 0; i < nt; i++) {
      const int *p = terminals + 3 * i;
      if (p[0] != a)
        continue;
      int y = p[1], x = p[2];
      if (y < 0 || y >= H || x < 0 || x >= W)
        continue;
      for (int j = next[y]; j < next[y + 1]; j++) {
        if (runs[j].start <= x && x < runs[j].end) {
          located[i] = 1;
          int l = find(i), r = find(j);
          runs[std::max(l, r)].component = std::min(l, r);
          break;
        }
      }
    }
    return next;
  }
  void forget(Cuts &cur) {
    const int offset = cur[0] - first[H];
    if (!offset)
      return;
    // The relative order of the frontier decides the retained root ID.
    // Finish every find on the old labels before overwriting any vertex.
    renumber.assign(runs.size(), -1);
    std::vector<Summary> keep;
    keep.reserve(runs.size() - offset);
    for (int i = 0; i < (int)runs.size(); i++) {
      if (i == first[H])
        i = cur[0];
      if (i == (int)runs.size())
        break;
      int r = find(i);
      if (renumber[r] < 0)
        renumber[r] = (int)keep.size();
      keep.push_back(runs[i]);
      keep.back().component = renumber[r];
    }
    runs.swap(keep);
    for (int &z : cur)
      z -= offset;
  }
};
int prove(const double *b, int n, const unsigned char *m, int h, int w,
          double pitch, int f, int k, int nt, const int *term, int *out,
          Int *stats) {
  if (n < 3 || !b || !m || !term || !out || !stats || nt < 2 || nt > 1024 ||
      h < 1 || w < 1 || std::max(h, w) > 10000 || pitch < .01 || pitch > .15 ||
      f < 1 || f > 48 || k < 8 || k > 4096)
    throw Invalid{};
  auto size = mul(exact(pitch), 1, f);
  stats[0] = grid;
  Cut z(h, w, m, f, nt, term);
  for (int a = 0; a < k; a++) {
    auto current = z.sweep(stencil(b, n, k, a, size, stats, 1024), a);
    stats[2] += current.back() - current[0];
    stats[3] = std::max(stats[3], (Int)z.runs.size());
    if (!a)
      z.first = current;
    else {
      z.adjacent(current, z.prev);
      if (a > 1)
        z.forget(current);
    }
    z.prev.swap(current);
  }
  z.adjacent(z.prev, z.first);
  for (int j = 0; j < nt; j++)
    out[j] = z.located[j] ? z.find(j) : -1;
  return 1;
}
} // namespace rolling
extern "C" int streamcut11(const double *b, int n, const unsigned char *m,
                           int h, int w, double pitch, int f, int k, int nt,
                           const int *term, int *out, proof::Int *stats) {
  try {
    return rolling::prove(b, n, m, h, w, pitch, f, k, nt, term, out, stats);
  } catch (...) {
    return -1;
  }
}
