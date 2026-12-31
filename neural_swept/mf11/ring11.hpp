// Within Demand. Every rotation tests a source, destination and sweep.
// A required-free cell covered by either endpoint never has to be tested
// AGAIN for the sweep. No assumption that the angular predicate is exact,
// or that it agrees with endpoint masks on floating point boundaries.
std::vector<std::vector<Link>> endpoints;
const std::vector<Link> &position_mask(int a) {
  if (endpoints.empty())
    endpoints.resize(k);
  auto &v = endpoints[a];
  if (v.empty())
    v = Plane::mask(a, false);
  return v;
}
std::vector<Link> remainder(int a) {
  auto &first = position_mask(a);
  auto &last = position_mask((a + 1) % k);
  const int d = int(std::ceil((s.radius + safe + 1.e-6) / pitch + 1.5));
  if (d > 128)
    throw std::bad_alloc();
  const int width = 2 * d + 1;
  std::vector<unsigned char> covered(width * width, 0);
  for (const auto *layer : {&first, &last}) {
    for (const auto &z : *layer) {
      const int t = (z.y + d) * width + d;
      std::fill(covered.begin() + t + z.lo, covered.begin() + t + z.hi, 1);
    }
  }
  Pose p{{0, 0}, double(a) * Lattice::tau / k},
      q{{0, 0}, double(a + 1) * Lattice::tau / k};
  std::vector<Link> links;
  for (int i = -d; i <= d; ++i) {
    int from = d + 1;
    for (int j = -d; j <= d + 1; ++j) {
      V c{pitch * j, pitch * i};
      bool blocked = false;
      if (j <= d && !covered[(d + i) * width + d + j] &&
          c.norm() <= s.radius + safe + .708 * pitch + 1.e-6) {
        ++tests;
        blocked = !raster.possible(p, q, c);
      }
      if (blocked) {
        if (from > d)
          from = j;
      } else if (from <= d) {
        links.push_back({i, from, j});
        from = d + 1;
      }
    }
    tick();
  }
  parts += links.size();
  return links;
}
Table prepare(int a, bool turn) {
  auto table = group_table(turn ? remainder(a) : position_mask(a), factor);
  if (!turn)
    return table;
  // A residual forbidden subcell which does not overlap an endpoint
  // subcell may still lie inside the same input pixel. Dropping those is
  // optional. Here we keep them to preserve phase-independent semantics.
  return table;
}
