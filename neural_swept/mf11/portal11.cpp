// Conservative *rejection* by disconnected cells. Each edge of the optimistic
// graph must have an opening in a necessary, robot-inscribed-ball free space.
// Cost and geometry depend on resolution, not map name or precomputed labels.
#include "solid11.cpp"
namespace mf11 {
struct Portal {
  Scene &s;
  double rad, extent;
  int H, W;
  struct Item {
    int i, j;
    uint64_t mask;
  };
  std::vector<Item> kernel;
  int64_t reached = 0, edges = 0, comparisons = 0;
  Portal(Scene &scene) : s(scene), H(s.rows), W(s.cols) {
    Poly body(int(s.body.size()));
    body.reset(s.body, Pose{});
    // An inscribed disc around the reference centre stays in the footprint.
    rad = -body.disc({0, 0}, 0.).d;
    extent = (safe + rad - 1.e-7) / s.r + (s.discs ? .5 : 0.);
  }
  bool useful() const {
    // Fall back to no negative decision whenever the proof is inapplicable.
    return rad > 1.e-7 && std::isfinite(extent) && extent >= 1. &&
           extent <= 48.;
  }
  void precompute() {
    int b = int(std::ceil(extent)) + 1;
    for (int i = -b; i <= b; i++)
      for (int j = -b; j <= b; j++) {
        // Horizontal portal [0,1] x {0}. Occupied cell [j,j+1] x [i,i+1].
        double w = s.discs ? 0. : .5, dx = i + .5, dy = j + .5,
               x = std::max(0., std::abs(dx) - w);
        if (x >= extent)
          continue;
        uint64_t mask = 0;
        for (int k = 0; k < 64; k++) {
          // Closed subinterval is contained in one convex expanded entity as
          // soon as both endpoints lie strictly inside it. No midpoint sampling
          // proof.
          double y = std::max(0., std::abs((k + .5) / 64. - dy) + .5 / 64. - w);
          if (x * x + y * y < extent * extent - 1.e-11)
            mask |= uint64_t(1) << k;
        }
        if (mask)
          kernel.push_back({i, j, mask});
      }
  }
  bool pass(int r, int c, bool vertical) {
    uint64_t covers = 0;
    ++edges;
    for (auto m : kernel) {
      int y = r + (vertical ? m.j : m.i), x = c + (vertical ? m.i : m.j);
      if (y >= 0 && x >= 0 && y < H && x < W && s.grid[y * W + x]) {
        comparisons++;
        covers |= m.mask;
        if (covers == ~uint64_t(0))
          return false;
      }
    }
    return true;
  }
  int can_connect(Pose p, Pose q, int cap) {
    if (!useful())
      return -1;
    auto cell = [&](Pose z) {
      V x = s.toLocal(z.p - s.origin.p);
      int c = int(std::floor(x.x / s.r)), r = int(std::floor(x.y / s.r));
      if (r < 0 || c < 0 || r >= H || c >= W)
        return -1;
      return r * W + c;
    };
    int first = cell(p), last = cell(q);
    if (first < 0 || last < 0)
      return -1;
    if (first == last)
      return 1;
    precompute();
    std::vector<unsigned char> seen(H * W);
    std::vector<int> open;
    open.push_back(first);
    seen[first] = 1;
    for (size_t i = 0; i < open.size(); ++i) {
      int a = open[i], r = a / W, c = a % W;
      if (++reached > cap)
        return -2;
      for (int j = 0; j < 4; j++) {
        int y = r + Lattice::dy[j], x = c + Lattice::dx[j];
        if (y < 0 || x < 0 || y >= H || x >= W)
          continue;
        int dest = y * W + x;
        if (seen[dest] || s.grid[dest])
          continue; // extent >= 1 covers even corners.
        if (pass(std::max(r, y), std::max(c, x), r == y)) {
          if (dest == last)
            return 1;
          seen[dest] = 1;
          open.push_back(dest);
        }
      }
    }
    return 0;
  }
};
} // namespace mf11
extern "C" int portal11(Scene *s, const Pose *p, int cap, double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->r <= 0 || !p[0].valid() ||
      !p[1].valid())
    return -1;
  Portal graph(*s);
  int ok = graph.can_connect(p[0], p[1], cap);
  info[0] = graph.rad;
  info[1] = graph.extent;
  info[2] = graph.reached;
  info[3] = graph.edges;
  info[4] = graph.comparisons;
  return ok;
}
