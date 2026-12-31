// Same 65-point kinematic test as MF10. Return endpoint PVA residual too.
// This does NOT certify continuous speed. The 90 mm geometry test is separate.
extern "C" int dynamic11(const Curve *c, const double *t, int n, double *out) {
  double vmax = 0, amax = 0, wmax = 0, bmax = 0, join = 0;
  Pose previous[3] = {};
  for (int i = 0; i < n; ++i) {
    const auto &h = c[i];
    Pose q0[3] = {h[0], h[1], h[2] * 2.};
    if (i)
      for (int d = 0; d <= 2; d++) {
        V u = q0[d].p - previous[d].p;
        join = std::max({join, std::abs(u.x), std::abs(u.y),
                         std::abs(q0[d].a - previous[d].a)});
      }
    for (int j = 0; j <= 64; ++j) {
      double z = t[i] * (double(j) / 64.);
      Pose v = h[5] * 5., a = h[5] * 20.;
      for (int k = 4; k >= 1; k--)
        v = v * z + h[k] * double(k);
      for (int k = 4; k >= 2; k--)
        a = a * z + h[k] * double(k * (k - 1));
      if (!v.valid() || !a.valid())
        return 0;
      vmax = std::max(vmax, v.p.sq());
      amax = std::max(amax, a.p.sq());
      wmax = std::max(wmax, std::abs(v.a));
      bmax = std::max(bmax, std::abs(a.a));
      if (j == 64) {
        previous[0] = at(h, z);
        previous[1] = v;
        previous[2] = a;
      }
    }
  }
  out[0] = std::sqrt(vmax);
  out[1] = std::sqrt(amax);
  out[2] = wmax;
  out[3] = bmax;
  out[4] = join;
  return join < 1e-7 && std::max({out[0] / 1.25, out[1] / 1.55, wmax / 2.1,
                                  bmax / 4.5}) <= 1.000001;
}
