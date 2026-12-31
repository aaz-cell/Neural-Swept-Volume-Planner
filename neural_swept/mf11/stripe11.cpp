// 11.67. The same optimistic necessary-condition graph as portal11.cpp.
// Move skipping of empty footprint-width scanlines ahead of mask evaluation.
#include "portal11.cpp"
#include <cstring>
namespace mf11 {
struct Stripe : Portal {
  int b = 0, w = 0;
  std::vector<uint64_t> rows[2];
  long long stripes = 0;
  explicit Stripe(Scene &s) : Portal(s) {}
  void index() {
    precompute();
    b = int(std::ceil(extent)) + 1;
    w = 2 * b + 1;
    for (auto &t : rows)
      t.assign(w * w, 0);
    for (auto item : kernel) {
      rows[0][(b + item.i) * w + b + item.j] = item.mask;
      rows[1][(b + item.j) * w + b + item.i] = item.mask;
    }
  }
  bool pass_row(int y, int x, bool side) {
    ++edges;
    int left = std::max(0, x - b), right = std::min(W, x + b + 1);
    int top = std::min(H, y + b + 1);
    uint64_t covered = 0;
    for (int r = std::max(0, y - b); r < top; ++r) {
      auto mask = rows[side].data() + (r - y + b) * w + (left - x + b);
      auto a = s.grid + int64_t(r) * W + left;
      for (int offset = 0; offset < right - left; offset += 8) {
        ++stripes;
        uint64_t nonempty = 0;
        int size = std::min(8, right - left - offset);
        std::memcpy(&nonempty, a + offset, size);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        nonempty = __builtin_bswap64(nonempty);
#endif
        while (nonempty) {
          int i = __builtin_ctzll(nonempty) / 8;
          nonempty &= ~(uint64_t(255) << (i * 8));
          uint64_t update = mask[offset + i];
          if (update) {
            ++comparisons;
            covered |= update;
            if (covered == ~uint64_t(0))
              return false;
          }
        }
      }
    }
    return true;
  }
  int traverse(Pose p, Pose q, int max) {
    if (!useful() || 1LL * H * W > 2000000000LL)
      return -1;
    auto node = [&](Pose z) {
      V x = s.toLocal(z.p - s.origin.p);
      double a = x.x / s.r, b = x.y / s.r;
      if (!(a >= 0 && b >= 0 && a < W && b < H))
        return -1;
      return int(b) * W + int(a);
    };
    int start = node(p), end = node(q);
    if (start < 0 || end < 0)
      return -1;
    if (start == end)
      return 1;
    index();
    std::vector<unsigned char> seen(H * W);
    std::vector<int> todo(1, start);
    seen[start] = 1;
    for (size_t k = 0; k < todo.size(); ++k) {
      if (++reached > max)
        return -2;
      int r = todo[k] / W, c = todo[k] % W;
      for (int j = 0; j < 4; ++j) {
        int y = r + Lattice::dy[j], x = c + Lattice::dx[j];
        if (y < 0 || x < 0 || y >= H || x >= W)
          continue;
        int dest = y * W + x;
        if (seen[dest] || s.grid[dest])
          continue;
        if (pass_row(std::max(r, y), std::max(c, x), r == y)) {
          if (dest == end)
            return 1;
          seen[dest] = 1;
          todo.push_back(dest);
        }
      }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int stripe11(mf11::Scene *s, const mf11::Pose *p, int cap,
                        double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->r <= 0 || !p[0].valid() ||
      !p[1].valid())
    return -1;
  try {
    mf11::Stripe a(*s);
    int ans = a.traverse(p[0], p[1], cap);
    info[0] = a.rad;
    info[1] = a.extent;
    info[2] = a.reached;
    info[3] = a.edges;
    info[4] = a.comparisons;
    info[5] = a.stripes;
    return ans;
  } catch (...) {
    return -1;
  }
}
