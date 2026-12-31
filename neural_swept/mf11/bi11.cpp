// A material disc moves continuously under the rigid transform even when
// its centre differs from the reference point. Nonconnection is necessary;
// union of cells on this graph never suffices for a positive certificate.
#include "stripe11.cpp"
namespace mf11 {
struct Twin : Stripe {
  V mark{};
  explicit Twin(Scene &scene) : Stripe(scene) {}
  void inscribe() {
    Poly body(int(s.body.size()));
    body.reset(s.body, Pose{});
    V step = (body.hi - body.lo) * (1. / 12.);
    auto try_point = [&](V z) {
      double reach = -body.disc(z, 0.).d;
      if (reach > rad + 1e-10) {
        mark = z;
        rad = reach;
      }
    };
    for (int i = 0; i < 12; i++)
      for (int j = 0; j < 12; j++)
        try_point(
            {body.lo.x + step.x * (i + .5), body.lo.y + step.y * (j + .5)});
    // Improve locally. This is not claimed to be a largest circle.
    for (int a = 0; a < 3; ++a) {
      auto prev = mark;
      step = step * .5;
      for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
          try_point(prev + V{i * step.x, j * step.y});
    }
    extent = (safe + rad - 1.e-7) / s.r + (s.discs ? .5 : 0.);
  }
  int search(Pose p, Pose q, int cap, bool shift) {
    if (shift)
      inscribe();
    if (!useful() || 1LL * H * W > 2000000000LL)
      return -1;
    auto cell = [&](Pose z) {
      V x = s.toLocal(z.p + Rot(z.a)(mark) - s.origin.p);
      double a = x.x / s.r, b = x.y / s.r;
      if (!(a >= 0 && b >= 0 && a < W && b < H))
        return -1;
      return int(b) * W + int(a);
    };
    int u = cell(p), v = cell(q);
    if (u < 0 || v < 0)
      return -1;
    if (u == v)
      return 1;
    if (s.grid[u] || s.grid[v])
      return 0;
    index();
    std::vector<unsigned char> seen(H * W);
    std::vector<int> work[2];
    size_t head[2] = {0, 0};
    work[0].push_back(u);
    work[1].push_back(v);
    seen[u] = 1;
    seen[v] = 2;
    while (head[0] < work[0].size() && head[1] < work[1].size()) {
      size_t a = work[0].size() - head[0], b = work[1].size() - head[1];
      int k = a > b || (a == b && head[0] > head[1]);
      if (++reached > cap)
        return -2;
      int z = work[k][head[k]++], r = z / W, c = z % W;
      for (int j = 0; j < 4; j++) {
        int y = r + Lattice::dy[j], x = c + Lattice::dx[j];
        if (y < 0 || x < 0 || y >= H || x >= W)
          continue;
        int dest = y * W + x;
        if (seen[dest] == k + 1 || s.grid[dest])
          continue;
        if (pass_row(std::max(r, y), std::max(c, x), r == y)) {
          if (seen[dest] != 0)
            return 1;
          seen[dest] = k + 1;
          work[k].push_back(dest);
        }
      }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int twin11(mf11::Scene *s, const mf11::Pose *p, int cap, int shift,
                      double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->r <= 0 || !p[0].valid() ||
      !p[1].valid())
    return -1;
  try {
    mf11::Twin a(*s);
    int ans = a.search(p[0], p[1], cap, shift);
    info[0] = a.rad;
    info[1] = a.extent;
    info[2] = a.reached;
    info[3] = a.edges;
    info[4] = a.comparisons;
    info[5] = a.stripes;
    info[6] = a.mark.x;
    info[7] = a.mark.y;
    return ans;
  } catch (...) {
    return -1;
  }
}
