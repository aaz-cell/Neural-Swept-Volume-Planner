// A low cost necessary condition at a one-cell gate. Numerical guards
// are in the direction of *retaining* uncertain space. No scene labels.
#include "dyadic11.cpp"
namespace slices {
using namespace proof;
constexpr int bins = 64, per_edge = 4;
struct Point {
  A x, y;
};
bool contains(const double *b, int n) {
  int winding = 0;
  for (int i = 0; i < n; ++i) {
    int j = (i + 1) % n;
    A x = exact(b[i * 2]), y = exact(b[i * 2 + 1]), u = exact(b[j * 2]),
      v = exact(b[j * 2 + 1]);
    if (max(x.mag(), y.mag()) > 4 * q)
      return false;
    A cross = product(x, v) - product(y, u);
    if (cross.l <= 0 && cross.h >= 0)
      return false;
    bool up = b[i * 2 + 1] <= 0 && b[j * 2 + 1] > 0,
         down = b[i * 2 + 1] > 0 && b[j * 2 + 1] <= 0;
    if (up && cross.l > 0)
      ++winding;
    if (down && cross.h < 0)
      --winding;
  }
  return winding != 0;
}
bool determine(const double *b, int n, double size, Int *diag) {
  A h = exact(size);
  if (h.l <= 0 || !contains(b, n))
    return false;
  std::vector<Point> pts;
  Int xlo = lim, xhi = -lim, ylo = lim, yhi = -lim;
  for (int i = 0; i < n; ++i) {
    int j = (i + 1) % n;
    A x = exact(b[2 * i]), y = exact(b[2 * i + 1]);
    xlo = min(x.l, xlo);
    xhi = max(x.h, xhi);
    ylo = min(y.l, ylo);
    yhi = max(y.h, yhi);
    for (int a = 0; a < per_edge; ++a) {
      auto interp = [&](A z, double t) {
        return mul(z, per_edge - a, per_edge) + mul(exact(t), a, per_edge);
      };
      pts.push_back({interp(x, b[2 * j]), interp(y, b[2 * j + 1])});
    }
  }
  const Int needed = h.h - 18 * q / 100 + q / 1000000;
  if (min(xhi - xlo, yhi - ylo) <= needed)
    return false;
  Int all = lim;
  for (int j = 0; j < bins; ++j) {
    A theta = mul(A(HALF_PI, HALF_PI + 1), 4 * j, bins), s, c;
    trig(theta.mid(), s, c);
    Int da = theta.err(theta.mid()) + up(2 * (HALF_PI + 1), bins);
    Int low = lim, high = -lim;
    for (auto p : pts) {
      Int motion = up(Big(da) * (p.x.mag() + p.y.mag()), q);
      A error(-motion, motion);
      A x = product(p.x, c) - product(p.y, s) + error;
      if (2 * x.mag() > h.l)
        continue;
      A y = product(p.x, s) + product(p.y, c) + error;
      if (y.mag() > h.l)
        continue;
      low = min(low, y.h);
      high = max(high, y.l);
    }
    if (high - low <= needed)
      return false;
    all = min(all, high - low);
  }
  diag[1] = all;
  return true;
}
// The two squares straddle the opening in each affected direction.
// Splitting free cells into four quadrants represents the cuts exactly.
// A true positive-clearance path has a face-adjacent quadrant walk.
// Crop only by the maximum travel length. The real, uncut occupancy is
// always used when testing for a wall. Never count a crop edge as a wall.
int flood(const unsigned char *occ, int H, int W, double h, const double *ends,
          double T, Int *diag) {
  if (H <= 0 || W <= 0 || H > 4096 || W > 4096 || T < 0 || T > 1000 ||
      !std::isfinite(T))
    return -1;
  int starts[4], goals[4], n = 0, m = 0;
  for (int j = 0; j < 2; ++j)
    for (int d = 0; d < 2; ++d) {
      double x = ends[j * 2 + d];
      if (!(x >= 0 && x < h * (d == 0 ? W : H)))
        return -1;
    }
  int rad = T == 0 ? max(H, W) + 2 : int(ceil(1.26 * T / h)) + 3;
  int ax = int(ends[0] / h), ay = int(ends[1] / h);
  int lx = max(0, ax - rad), ly = max(0, ay - rad);
  int X = min(W, ax + rad + 1), Y = min(H, ay + rad + 1);
  int width = 2 * (X - lx), height = 2 * (Y - ly);
  if (width * height > 2400000)
    return -1;
  auto match = [&](double x, double y, int *v, int &k) {
    x = x * 2 / h;
    y = y * 2 / h;
    constexpr double slip = 1.e-7;
    for (int j = int(floor(y - slip)); j <= int(floor(y + slip)); ++j)
      for (int i = int(floor(x - slip)); i <= int(floor(x + slip)); ++i) {
        if (i < 2 * lx || i >= 2 * X || j < 2 * ly || j >= 2 * Y)
          continue;
        if (occ[(j / 2) * W + i / 2])
          continue;
        v[k++] = (j - 2 * ly) * width + (i - 2 * lx);
      }
  };
  match(ends[0], ends[1], starts, n);
  match(ends[2], ends[3], goals, m);
  if (!n || !m)
    return -1;
  std::vector<uint8_t> seen(height * width);
  std::vector<int> next;
  auto visit = [&](int j) {
    if (!seen[j]) {
      seen[j] = 1;
      next.push_back(j);
    }
  };
  for (int j = 0; j < n; ++j)
    visit(starts[j]);
  for (size_t it = 0; it < next.size(); ++it) {
    int u = next[it];
    diag[2]++;
    for (int v = 0; v < m; ++v)
      if (goals[v] == u)
        return 0;
    int y = u / width, x = u % width;
    int Y0 = ly + y / 2, X0 = lx + x / 2;
    int cell = Y0 * W + X0;
    bool horizontal =
        (Y0 == 0 || occ[cell - W]) && (Y0 == H - 1 || occ[cell + W]);
    bool vertical =
        (X0 == 0 || occ[cell - 1]) && (X0 == W - 1 || occ[cell + 1]);
    if (!horizontal)
      visit(u + 1 - 2 * (x & 1));
    if (!vertical)
      visit(u + (1 - 2 * (y & 1)) * width);
    if ((x & 1) ? x + 1 < width && !occ[cell + 1] : x > 0 && !occ[cell - 1])
      visit(u + 2 * (x & 1) - 1);
    if ((y & 1) ? y + 1 < height && !occ[cell + W] : y > 0 && !occ[cell - W])
      visit(u + (2 * (y & 1) - 1) * width);
  }
  return 1;
}
} // namespace slices
extern "C" int slice11(const double *b, int n, const unsigned char *occ, int H,
                       int W, double h, const double *ends, double T,
                       proof::Int *diag) {
  try {
    if (!(h >= .08 && h <= 2.) || n < 3 || n > 300)
      return -1;
    if (!slices::determine(b, n, h, diag))
      return 0;
    diag[0] = 1;
    return slices::flood(occ, H, W, h, ends, T, diag);
  } catch (...) {
    return -1;
  }
}
