// Reduce an exact high-resolution stencil on a map with repeated subrows.
// If the centre has phase q=y%f, the source row of a forbidden offset t
// is floor(y/f) + floor((q+t)/f). All forbidden columns in the same row
// can be unioned exactly. Never fill a hole in a nonconvex stencil.
static std::vector<std::vector<Link>> group_table(std::vector<Link> raw,
                                                  int f) {
  std::vector<std::vector<Link>> tables(f);
  for (int q = 0; q < f; ++q) {
    auto &links = tables[q];
    std::vector<Link> shifted;
    shifted.reserve(raw.size());
    for (auto z : raw) {
      int sum = q + z.y;
      int b = sum / f - (sum % f < 0);
      shifted.push_back({b * f - q, z.lo, z.hi});
    }
    std::sort(shifted.begin(), shifted.end(), [](Link a, Link b) {
      return std::tie(a.y, a.lo, a.hi) < std::tie(b.y, b.lo, b.hi);
    });
    for (const auto &z : shifted) {
      if (!links.empty() && links.back().y == z.y && links.back().hi >= z.lo) {
        links.back().hi = std::max(links.back().hi, z.hi);
      } else
        links.push_back(z);
    }
    std::sort(links.begin(), links.end(),
              [](Link a, Link b) { return a.hi - a.lo > b.hi - b.lo; });
  }
  return tables;
}
