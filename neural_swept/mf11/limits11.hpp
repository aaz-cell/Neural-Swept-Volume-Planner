// Independent continuous-time check on Bezier velocities and accelerations.
// Integrated into the optional non-stop alternatives, diagnostic for MF10
// parity.
namespace mf11 {
struct Limits {
  int pieces = 0, maxDepth = 0;
  double peak = 0., upper = 0.;
  static double ratio(Pose v, int d) {
    if (!v.valid())
      return std::numeric_limits<double>::infinity();
    return std::max(v.p.norm() / (d == 1 ? 1.25 : 1.55),
                    std::abs(v.a) / (d == 1 ? 2.1 : 4.5));
  }
  int prove(const Pose *x, int m, int order, int depth) {
    ++pieces;
    maxDepth = std::max(maxDepth, depth);
    double hi = 0;
    for (int j = 0; j < m; j++)
      hi = std::max(hi, ratio(x[j], order));
    peak = std::max({peak, ratio(x[0], order), ratio(x[m - 1], order)});
    if (peak > 1.)
      return 0;
    if (hi + 1e-10 <= 1.) {
      upper = std::max(upper, hi + 1e-10);
      return 1;
    }
    if (depth >= 16)
      return -1;
    std::array<Pose, 5> a, b, work;
    for (int i = 0; i < m; ++i)
      work[i] = x[i];
    for (int k = 0; k < m; k++) {
      a[k] = work[0];
      b[m - 1 - k] = work[m - 1 - k];
      for (int j = 0; j < m - k - 1; ++j)
        work[j] = (work[j] + work[j + 1]) * .5;
    }
    int l = prove(a.data(), m, order, depth + 1);
    if (l == 0)
      return 0;
    int r = prove(b.data(), m, order, depth + 1);
    return r == 0 ? 0 : std::min(l, r);
  }
  int segment(const Curve &b, double T) {
    std::array<Pose, 5> dv;
    for (int k = 0; k < 5; k++)
      dv[k] = (b[k + 1] + b[k] * (-1.)) * (5. / T);
    int v = prove(dv.data(), 5, 1, 0);
    if (!v)
      return 0;
    for (int k = 0; k < 4; k++)
      dv[k] = (dv[k + 1] + dv[k] * (-1.)) * (4. / T);
    int a = prove(dv.data(), 4, 2, 0);
    return a == 0 ? 0 : std::min(a, v);
  }
};
} // namespace mf11
extern "C" int limits11(const Curve *ctrl, const double *t, int n, int *codes,
                        double *info) {
  int rc = 1;
  for (int i = 0; i < n; ++i) {
    Limits l;
    int z = l.segment(ctrl[i], t[i]);
    codes[i] = z;
    info[4 * i] = l.peak;
    info[4 * i + 1] = z == 1 ? l.upper : 1e30;
    info[4 * i + 2] = l.pieces;
    info[4 * i + 3] = l.maxDepth;
    if (z == 0 || rc == 1)
      rc = z;
  }
  return rc;
}
