// Use the union of consecutive closed occupied cells in a row. No map
// resizing and no obstacle disc substitution. Identical temporal schedule.
#include <cstring>
namespace second_distance {
struct RunDistance : Distance {
  RunDistance(const unsigned char *a, int m, int n, double r, bool disc,
              std::vector<Edge> storage)
      : Distance{a, m, n, r, disc, std::move(storage)} {}
  double block(V z, double w, double h) const {
    double least = std::numeric_limits<double>::infinity();
    bool inside = false;
    for (auto const &e : edges) {
      inside ^= e.ray(z);
      V d = e.a - z;
      V gap{std::max(0., std::abs(d.x) - w), std::max(0., std::abs(d.y) - h)};
      least = std::min(least, gap.sq());
      // Segment-rectangle separating axes. The tolerance can only
      // mark additional poses as touching.
      if (std::max(e.a.x, e.b.x) >= z.x - w - 1.e-11 &&
          std::max(e.a.y, e.b.y) >= z.y - h - 1.e-11 &&
          std::min(e.a.x, e.b.x) <= z.x + w + 1.e-11 &&
          std::min(e.a.y, e.b.y) <= z.y + h + 1.e-11 &&
          std::abs(e.u.cross(d)) <=
              (h + 1.e-11) * std::abs(e.u.x) + (w + 1.e-11) * std::abs(e.u.y))
        return 0.;
      for (int i : {-1, 1})
        for (int j : {-1, 1})
          least = std::min(least, e.distance2({z.x + i * w, z.y + j * h}));
    }
    return inside ? 0. : std::sqrt(least);
  }
  double one(double x, double y, double yaw, const double *body, int n) {
    if (disc || pitch >= .4)
      return Distance::one(x, y, yaw, body, n);
    double bx = 1.e100, by = bx, tx = -bx, ty = -bx;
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
    if (best <= 0.)
      return best;
    for (int i = 0; i < n; ++i) {
      Edge &e = edges[i];
      e.b = edges[(i + 1) % n].a;
      e.u = e.b - e.a;
      if (!(e.u.sq() > 0))
        return std::numeric_limits<double>::quiet_NaN();
      e.inv = 1. / e.u.sq();
    }
    for (double pad = .15;; pad *= 3.) {
      double r = std::min(pad, best) + 1.e-9;
      auto lo = [&](double a) {
        return int(std::floor(std::max(0., a - r) / pitch));
      };
      auto hi = [&](double b, int extent) {
        return std::min(
            extent,
            1 + int(std::floor(std::clamp(b + r, 0., pitch * extent) / pitch)));
      };
      int left = lo(bx), right = hi(tx, W), down = lo(by), up = hi(ty, H);
      for (int j = down; j < up; ++j) {
        double gapy = std::max({0., by - (j + 1) * pitch, j * pitch - ty});
        if (gapy > best + 1.e-9)
          continue;
        const auto row = occ + (int64_t)j * W;
        cells += right - left;
        int i = left;
        while (i < right) {
          auto first =
              (const unsigned char *)std::memchr(row + i, 1, right - i);
          if (!first)
            break;
          i = int(first - row);
          auto past = (const unsigned char *)std::memchr(row + i, 0, right - i);
          int k = past ? int(past - row) : right;
          double gapx = std::max({0., bx - k * pitch, i * pitch - tx});
          if (gapx * gapx + gapy * gapy <= (best + 1.e-9) * (best + 1.e-9)) {
            ++pairs;
            best =
                std::min(best, block({.5 * (i + k) * pitch, (j + .5) * pitch},
                                     .5 * (k - i) * pitch, .5 * pitch));
            if (best <= 0.)
              return best;
          }
          i = k + 1;
        }
      }
      // Expanding the box can revisit runs. Every omitted cell is
      // farther than pad or farther than the current best.
      if (best <= pad)
        return best;
    }
  }
};
} // namespace second_distance
