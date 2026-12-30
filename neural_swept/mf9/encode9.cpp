// Fused implementation of MF7 compact + MF8 encode. Inputs are row-major.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" int encode9(int m, int n, int no, int d, const double *a,
                       const double *c, const double *t, const double *o,
                       double *g, double radius, double w, double h, double r,
                       float *out) {
  if (m <= 0 || n <= 0 || d <= 0 || no <= 0 || radius <= 0)
    return 1;
  const double l = std::max({.01, w, h});
  double sum[26] = {}, peak[26], v2 = 0, nx = 0, ny = 0;
  std::fill_n(peak, 26, -INFINITY);
  std::vector<double> mean(d), norm(m);
  for (int i = 0; i < m; i++) {
    double *p = g + i * d;
    for (int j = 0; j < d; j++) {
      if (j % 3 == 2)
        p[j] /= radius;
      norm[i] += p[j] * p[j];
    }
    norm[i] = std::sqrt(norm[i]);
    for (int j = 0; j < d; j++) {
      p[j] /= std::max(norm[i], 1e-8);
      mean[j] += p[j] / m;
    }
  }
  for (int i = 0; i < m; i++, a += 23) {
    int k = int(a[22]);
    if (k < 0 || k >= n)
      return 2;
    double u = a[7], p[3] = {}, v[3] = {}, acc[3] = {};
    for (int j = 5; j >= 0; j--)
      for (int z = 0; z < 3; z++) {
        acc[z] = acc[z] * u + 2 * v[z];
        v[z] = v[z] * u + p[z];
        p[z] = p[z] * u + c[18 * k + 3 * j + z];
      }
    double co = cos(p[2]), si = sin(p[2]);
    double speed = hypot(v[0], v[1]);
    double x[26] = {a[8], .09 - a[8], u / t[k], double(k) / n};
    auto local = [&](int at, double dx, double dy) {
      x[at] = co * dx + si * dy;
      x[at + 1] = co * dy - si * dx;
    };
    local(4, a[9] - p[0], a[10] - p[1]);
    local(6, a[11], a[12]);
    x[8] = a[15];
    x[9] = norm[i];
    for (int j = 0; j < d; j++)
      x[10] += mean[j] * g[i * d + j];
    x[11] = norm[i] * r / l;
    x[12] = speed;
    x[13] = v[2];
    x[14] = std::clamp((v[0] * acc[1] - v[1] * acc[0]) /
                           pow(std::max(speed, .08), 3),
                       -5., 5.);
    std::fill_n(x + 15, 4, INFINITY);
    for (int j = 0; j < no; j++) {
      double dx = o[2 * j] - p[0], dy = o[2 * j + 1] - p[1];
      double dist = j == int(a[0]) ? 5 : hypot(dx, dy);
      double u1 = co * dx + si * dy, u2 = co * dy - si * dx;
      x[15] = std::min(x[15], u1 > 0 ? dist : 5.);
      x[16] = std::min(x[16], u1 < 0 ? dist : 5.);
      x[17] = std::min(x[17], u2 > 0 ? dist : 5.);
      x[18] = std::min(x[18], u2 < 0 ? dist : 5.);
    }
    local(19, v[0], v[1]);
    x[21] = radius;
    x[25] = t[k];
    for (int j = 2; j < d; j += 3)
      x[24] += std::abs(g[i * d + j]) * std::max(norm[i], 1e-8);
    v2 += std::pow(std::max(0., x[1]), 2);
    nx += a[11];
    ny += a[12];
    for (int j : {0, 1, 4, 5, 8, 15, 16, 17, 18, 19, 20, 21})
      x[j] /= l;
    for (int j = 0; j < 26; j++) {
      sum[j] += x[j];
      peak[j] = std::max(peak[j], x[j]);
    }
  }
  for (int j = 0; j < 26; j++) {
    out[j] = sum[j] / m;
    out[26 + j] = peak[j];
  }
  double tail[] = {
      w / l,      h / l,        double(m),
      d / 3.,     r / l,        double(n),
      double(no), sqrt(v2) / l, double(m > 1 && hypot(nx, ny) < .65 * m)};
  std::copy_n(tail, 9, out + 52);
  return 0;
}
