// Reallocate excess clearance of the selected chordal poses. The envelope
// bounds position changes at every pricing pose, not between those poses.
extern "C" void elastic11(Scene *s, const Pose *q, const V *dir, Pose *out,
                          int n, double target, double lambda, double beta,
                          int passes, double *info) {
  std::vector<double> x(n + 1), d(n + 1, 3.), lo(n + 1), hi(n + 1), w(n + 1);
  double maxold = 0;
  for (int i = 0; i <= n; i++) {
    x[i] = (out[i].p - q[i].p).dot(dir[i]);
    maxold = std::max(maxold, std::abs(x[i]));
    Hit h;
    s->query(out[i], 3. + target, &h, 1);
    d[i] = std::min(d[i], std::max(0., h.d - target));
    if (i > 0) {
      s->query((out[i - 1] + out[i]) * .5, 3. + target, &h, 1);
      double a = std::max(0., h.d - target);
      d[i - 1] = std::min(d[i - 1], a);
      d[i] = std::min(d[i], a);
    }
  }
  for (int j = 0; j <= n; j++) {
    lo[j] = x[j] - d[j];
    hi[j] = x[j] + d[j];
  }
  // 0.5 magnitude^2 + lambda/2 |D x|^2 + beta/2 |D^2 x|^2.
  // Include zero slope outside endpoints by ghost zeros. Fixed x0=xn=0.
  double lr = 1. / (1. + 4. * lambda + 16. * beta);
  auto get = [&](int i) { return i <= 0 || i >= n ? 0. : x[i]; };
  auto score = [&]() {
    double value = 0;
    for (int j = 0; j <= n; ++j) {
      double a = get(j) - get(j - 1), b = get(j + 1) - 2 * get(j) + get(j - 1);
      value += .5 * (x[j] * x[j] + lambda * a * a + beta * b * b);
    }
    return value;
  };
  info[0] = score();
  for (int k = 0; k < passes; ++k) {
    for (int i = 1; i < n; i++) {
      double a = get(i - 1) + get(i + 1), b = get(i - 2) + get(i + 2);
      double grad =
          x[i] + lambda * (2 * x[i] - a) + beta * (6 * x[i] - 4 * a + b);
      w[i] = std::clamp(x[i] - lr * grad, lo[i], hi[i]);
    }
    x.swap(w);
  }
  info[1] = score();
  info[2] = maxold;
  for (int j = 1; j < n; j++)
    out[j].p = q[j].p + dir[j] * x[j];
}
