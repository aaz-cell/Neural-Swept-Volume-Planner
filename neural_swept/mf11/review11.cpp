// Unsigned area-distance engine for the unchanged MF10 verification loops.
// No planner, contact, event or swept-bound code is shared. All calls are
// made in metres. Rows run in increasing local y, columns in increasing x.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace second_distance {
struct V {
  double x, y;
  V operator-(V b) const { return {x - b.x, y - b.y}; }
  V operator+(V b) const { return {x + b.x, y + b.y}; }
  V operator*(double s) const { return {x * s, y * s}; }
  double dot(V b) const { return x * b.x + y * b.y; }
  double cross(V b) const { return x * b.y - y * b.x; }
  double sq() const { return x * x + y * y; }
};
struct Edge {
  V a, b, u;
  double inv;
  double distance2(V z) const {
    auto d = z - a;
    return (d - u * std::clamp(d.dot(u) * inv, 0., 1.)).sq();
  }
  bool ray(V z) const {
    if ((a.y > z.y) == (b.y > z.y))
      return false;
    return (u.cross(z - a) > 0.) == (u.y > 0.);
  }
  bool hits(V z, double h) const {
    if (std::min(a.x, b.x) > z.x + h || std::min(a.y, b.y) > z.y + h ||
        std::max(a.x, b.x) < z.x - h || std::max(a.y, b.y) < z.y - h)
      return false;
    return std::abs(u.cross(z - a)) <= h * (std::abs(u.x) + std::abs(u.y));
  }
};
struct Distance {
  const unsigned char *occ;
  int H, W;
  double pitch;
  bool disc;
  std::vector<Edge> edges;
  long long cells = 0, pairs = 0;
  double distance(V z, double h) const {
    double least = std::numeric_limits<double>::infinity();
    bool inside = false;
    for (auto const &e : edges) {
      inside ^= e.ray(z);
      if (disc) {
        least = std::min(least, e.distance2(z));
        continue;
      }
      // Segment-square separating axes are x,y and the edge normal.
      if (e.hits(z, h + 1.e-11))
        return 0.;
      auto d = e.a - z;
      V gap{std::max(0., std::abs(d.x) - h), std::max(0., std::abs(d.y) - h)};
      least = std::min(least, gap.sq());
      for (int i : {-1, 1})
        for (int j : {-1, 1})
          least = std::min(least, e.distance2({z.x + i * h, z.y + j * h}));
    }
    // For a box with no edge crossing, its centre is a containment test.
    // Reverse containment was caught at a robot vertex above.
    return (inside ? 0. : std::sqrt(least)) - (disc ? h : 0.);
  }
  double one(double x, double y, double yaw, const double *body, int n) {
    double bx = 1e100, by = bx, tx = -bx, ty = -bx;
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (int j = 0; j < n; ++j) {
      V u{x + c * body[2 * j] - s * body[2 * j + 1],
          y + s * body[2 * j] + c * body[2 * j + 1]};
      bx = std::min(bx, u.x);
      by = std::min(by, u.y);
      tx = std::max(tx, u.x);
      ty = std::max(ty, u.y);
      edges[j].a = u;
    }
    double best = std::min({bx, by, W * pitch - tx, H * pitch - ty});
    if (best <= (disc ? -.5 * pitch : 0.))
      return best;
    for (int i = 0; i < n; ++i) {
      Edge &e = edges[i];
      e.b = edges[(i + 1) % n].a;
      e.u = e.b - e.a;
      if (!(e.u.sq() > 0))
        return std::numeric_limits<double>::quiet_NaN();
      e.inv = 1. / e.u.sq();
    }
    // Every cell excluded from the current box has distance >= pad.
    // A disc is a subset of its square. Expand if no close neighbour.
    int i0 = 0, i1 = 0, j0 = 0, j1 = 0;
    for (double pad = .15;; pad *= 3.) {
      double r = std::min(pad, std::max(0., best)) + 1.e-9;
      auto lo = [&](double a) {
        return int(std::floor(std::max(0., a - r) / pitch));
      };
      auto hi = [&](double b, int extent) {
        return std::min(
            extent,
            1 + int(std::floor(std::clamp(b + r, 0., pitch * extent) / pitch)));
      };
      int left = lo(bx), right = hi(tx, W), down = lo(by), up = hi(ty, H);
      for (int j = down; j < up; ++j)
        for (int i = left; i < right; ++i) {
          if (j >= j0 && j < j1 && i >= i0 && i < i1)
            continue;
          ++cells;
          if (!occ[(long long)j * W + i])
            continue;
          ++pairs;
          best = std::min(
              best, distance({(i + .5) * pitch, (j + .5) * pitch}, pitch * .5));
          if (best <= (disc ? -.5 * pitch : 0.))
            return best;
        }
      if (best <= pad)
        return best;
      i0 = left;
      i1 = right;
      j0 = down;
      j1 = up;
    }
  }
};
} // namespace second_distance
extern "C" int review11(const unsigned char *map, int H, int W, double size,
                        int disc, const double *origin, const double *body,
                        int n, const double *poses, int count, double *out,
                        std::int64_t *info) {
  using namespace second_distance;
  if (!map || !origin || !body || !poses || !out || !info || H <= 0 || W <= 0 ||
      size <= 0 || n < 3 || count < 0)
    return 0;
  Distance d{map, H, W, size, disc != 0, std::vector<Edge>(n)};
  double c = std::cos(origin[2]), s = std::sin(origin[2]);
  for (int i = 0; i < count; ++i) {
    auto p = poses + 3 * i;
    double x = p[0] - origin[0], y = p[1] - origin[1];
    double v = d.one(x * c + y * s, y * c - x * s, p[2] - origin[2], body, n);
    if (!std::isfinite(v))
      return 0;
    out[i] = v;
  }
  info[0] = d.pairs;
  info[1] = d.cells;
  return 1;
}
