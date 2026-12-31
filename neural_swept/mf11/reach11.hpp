// Optimistic cover of all continuous SE(2) paths. One integer mask per
// angular block. Only disconnection has mathematical meaning.
namespace mf11 {
template <size_t W> struct Voxel {
  std::array<uint64_t, W> value{};
  Voxel around() const {
    Voxel y;
    for (size_t k = 0; k < W; k++) {
      auto x = value[k];
      y.value[k] = x | (x << 1) | (x >> 1) | (value[(k + W - 1) % W] >> 63) |
                   (value[(k + 1) % W] << 63);
    }
    return y;
  }
  bool add(const Voxel &candidate, const Voxel &admissible) {
    uint64_t delta = 0;
    for (size_t i = 0; i < W; i++) {
      auto n = candidate.value[i] & admissible.value[i] & ~value[i];
      value[i] |= n;
      delta |= n;
    }
    return delta != 0;
  }
  void set(int k) { value[k / 64] |= (uint64_t(1) << (k % 64)); }
  bool get(int k) const {
    return bool(value[k / 64] & (uint64_t(1) << (k % 64)));
  }
  void remove(const Voxel &mask) {
    for (size_t k = 0; k < W; k++)
      value[k] &= ~mask.value[k];
  }
};

template <size_t W>
int flood(const unsigned char *grid, int h, int w, int f, int b,
          const Voxel<W> *forbidden, const int *src, const int *dst,
          double *info) {
  const int nx = w * f, ny = h * f, n = nx * ny;
  std::vector<Voxel<W>> allowed(n);
  for (auto &v : allowed)
    v.value.fill(~uint64_t(0));
  // Rasterize sufficient certificates of collision. Omitting any obstacle
  // enlarges the free set. The border is intentionally left unconstrained.
  for (int i = 0; i < h; i++)
    for (int j = 0; j < w; j++) {
      if (!grid[i * w + j])
        continue;
      int x0 = j * f + f / 2, y0 = i * f + f / 2;
      int xlo = std::max(0, x0 - b), xhi = std::min(nx, x0 + b + 1);
      int ylo = std::max(0, y0 - b), yhi = std::min(ny, y0 + b + 1);
      for (int y = ylo; y < yhi; y++) {
        int k = (y - y0 + b) * (2 * b + 1) + xlo - x0 + b;
        for (int x = xlo; x < xhi; x++)
          allowed[y * nx + x].remove(forbidden[k++]);
      }
    }
  std::vector<Voxel<W>> hit(n);
  std::vector<unsigned char> queued(n);
  auto inside = [&](const int *q) {
    return 0 <= q[0] && q[0] < ny && 0 <= q[1] && q[1] < nx && 0 <= q[2] &&
           q[2] < int(W * 64);
  };
  if (!inside(src) || !inside(dst))
    return -2;
  int l = src[0] * nx + src[1], r = dst[0] * nx + dst[1];
  if (!allowed[l].get(src[2]) || !allowed[r].get(dst[2]))
    return -1;
  std::queue<int> pending;
  pending.push(l);
  queued[l] = 1;
  hit[l].set(src[2]);
  while (!pending.empty()) {
    int k = pending.front();
    pending.pop();
    queued[k] = 0;
    info[0]++;
    while (hit[k].add(hit[k].around(), allowed[k])) {
    }
    if (k == r && hit[k].get(dst[2]))
      return 1;
    int x = k % nx, y = k / nx;
    auto spread = hit[k].around();
    for (int i = std::max(y - 1, 0); i <= std::min(y + 1, ny - 1); i++)
      for (int j = std::max(x - 1, 0); j <= std::min(x + 1, nx - 1); j++) {
        int z = i * nx + j;
        if (z != k && hit[z].add(spread, allowed[z]) && !queued[z]) {
          pending.push(z);
          queued[z] = 1;
        }
      }
  }
  return 0;
}
} // namespace mf11
extern "C" int reach11(const unsigned char *grid, int h, int w, int f, int b,
                       const void *blocked, int words, const int *src,
                       const int *dst, double *info) {
  if (f < 1 || h < 1 || w < 1 || b < 1 ||
      double(h) * w * f * f * words > 60000000)
    return -2;
  if (words == 1)
    return flood<1>(grid, h, w, f, b, static_cast<const Voxel<1> *>(blocked),
                    src, dst, info);
  if (words == 2)
    return flood<2>(grid, h, w, f, b, static_cast<const Voxel<2> *>(blocked),
                    src, dst, info);
  if (words == 4)
    return flood<4>(grid, h, w, f, b, static_cast<const Voxel<4> *>(blocked),
                    src, dst, info);
  return -2;
}
