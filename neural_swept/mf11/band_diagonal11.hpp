// Included only by the independent 11.120 variant of Plane.
// No allocation of a dense high-resolution cost map. A diagonal is needed
// for reachability only at a singleton pair of adjacent run endpoints.
bool upgraded = false, diagonal = false;
std::vector<std::vector<Link>> corner_masks;
std::vector<bool> priced;

bool gap_clear(int y, int x, int a, int dy, int dx) {
  int key = 2 * a + (dx == dy);
  if (corner_masks.empty()) {
    corner_masks.resize(2 * k);
    priced.assign(2 * k, false);
  }
  // Canonical sweep starts in the row of lesser y.
  if (dy < 0) {
    y += dy;
    x += dx;
    dx = -dx;
  }
  if (!priced[key]) {
    int radius = int(std::ceil((s.radius + safe + 1.e-6) / pitch + 1.5));
    if (radius > 128)
      throw std::bad_alloc();
    auto &stencil = corner_masks[key];
    Pose p{{0, 0}, double(a) * Lattice::tau / k};
    Pose q{{dx * pitch, pitch}, p.a};
    for (int i = -radius; i <= radius; ++i) {
      int first = radius + 1;
      for (int j = -radius; j <= radius + 1; ++j) {
        bool forbidden = false;
        if (j <= radius) {
          ++tests;
          forbidden = !raster.possible(p, q, {pitch * j, pitch * i});
        }
        if (forbidden) {
          if (first > radius)
            first = j;
        } else if (first <= radius) {
          stencil.push_back({i, first, j});
          first = radius + 1;
        }
      }
    }
    priced[key] = true;
    parts += stencil.size();
    tick();
  }
  for (auto &t : corner_masks[key]) {
    int r = y + t.y;
    if (r < 0 || r >= h)
      return false;
    const Row &row = free[r / factor];
    const int lo = x + t.lo, hi = x + t.hi;
    const auto it =
        std::lower_bound(row.begin(), row.end(), lo,
                         [](Span z, int value) { return z.hi <= value; });
    if (it == row.end() || it->lo > lo || it->hi < hi)
      return false;
  }
  return true;
}

template <class Fn>
void gaps(int y, const Node &n, Span span, const Layer &layer, Fn visit) {
  if (!diagonal || y < 0 || y >= h)
    return;
  // Only the two columns immediately outside span can connect a disjoint
  // adjacent row. Overlapping runs are already reachable by a vertical edge.
  for (int dx : {-1, 1}) {
    int into = dx < 0 ? span.lo - 1 : span.hi;
    if (into < 0 || into >= w)
      continue;
    int next = layer.find(y, into);
    if (next < 0)
      continue;
    auto other = layer.spans[next - layer.offset];
    if (other.lo < span.hi && span.lo < other.hi)
      continue;
    if (gap_clear(n.y, into - dx, n.a, y - n.y, dx))
      visit(next, into, into + 1, false);
  }
}
