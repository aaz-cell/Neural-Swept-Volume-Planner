// Each cell in this trellis is a trial state, not an accepted trajectory.
// Dijkstra-like lazy constraint generation: dropping rows underestimates
// every chain cost. If the minimizer visits no dropped positive penalty,
// it also minimizes the fully evaluated finite problem.
extern "C" int lazy11(Scene *s, const Pose *q, const V *dir, int n, int radius,
                      double h, double target, double beta, int mode,
                      unsigned char *keep, Pose *out, double *stats,
                      const int *center) {
  int m = 2 * radius + 1, cols = 2 * m - 1;
  using Vec = std::vector<double>;
  const double infinity = 1e30;
  Vec dp(m * m), next(m * m);
  std::vector<int> parent((n + 1) * m * m, -1), idx(n + 1, radius);
  std::vector<V> relative((n + 1) * m);
  auto seed = [&](int k) { return center ? center[k] : 0; };
  for (int j = 0; j <= n; ++j)
    for (int a = 0; a < m; ++a)
      relative[j * m + a] = dir[j] * (h * (a - radius + seed(j)));
  auto off = [&](int j, int a) { return relative[j * m + a]; };
  Vec costs((n * 2) * cols, 0.);
  auto state = [&](int row, int j) {
    int k = 1 + row / 2;
    if (row % 2 == 1)
      return Pose{q[k].p + off(k, j), q[k].a};
    Pose p = (q[k] + q[k - 1]) * .5;
    p.p = p.p + (dir[k] + dir[k - 1]) *
                    ((j - 2 * radius + seed(k) + seed(k - 1)) * h * .25);
    return p;
  };
  auto risk = [&](Pose p, double cap) {
    Hit z;
    s->query(p, cap, &z, 1);
    double gap = std::max(0., target - z.d);
    return 1300 * gap * gap + 18 * gap;
  };
  int touched = 0;
  auto fill = [&](int i) {
    int k = i % 2 ? m : cols;
    for (int j = 0; j < k; ++j)
      costs[i * cols + j] = risk(state(i, j), target);
    ++touched;
    keep[i] = 1;
  };
  // Rows represent edge midpoint, knot, ..., fixed end. Endpoints are
  // constants, independent of every path; no reason to inspect them here.
  for (int i = 0; i < 2 * n - 1; ++i) {
    if (mode == 1 || mode == 2 || mode == 3) {
      Hit z;
      double margin = mode == 1 ? 0. : mode == 2 ? .08 : .20;
      s->query(state(i, i % 2 ? radius : 2 * radius), target + margin, &z, 1);
      keep[i] = z.d < target + margin;
    }
    if (keep[i])
      fill(i);
  }
  auto minimize = [&]() {
    std::fill(dp.begin(), dp.end(), infinity);
    dp[radius * m + radius] = 0;
    for (int k = 1; k <= n; k++) {
      int l = k == n ? radius : 0, r = k == n ? radius : m - 1;
      std::fill(next.begin(), next.end(), infinity);
      for (int a = 0; a < m; ++a) {
        if (k == 1 && a != radius)
          continue;
        for (int b = l; b <= r; ++b) {
          if (center && std::abs(b - radius + seed(k)) > 9)
            continue;
          int key = a * m + b;
          V change = off(k, b) - off(k - 1, a);
          double inertia = (k == 1 || k == n ? 5. : 2.5) * change.sq();
          double base = .15 * off(k, b).sq() + costs[(2 * k - 1) * cols + b] +
                        costs[(2 * k - 2) * cols + a + b] + inertia;
          double best = infinity;
          int arg = -1;
          V vv = change - off(k - 1, a);
          for (int p = 0; p < m; ++p) {
            double u = dp[p * m + a];
            if (u >= best)
              continue;
            V e = k == 1 ? change : vv + off(k - 2, p);
            double v = u + beta * e.sq();
            if (v < best) {
              best = v;
              arg = p;
            }
          }
          next[key] = best + base;
          parent[k * m * m + key] = arg;
        }
      }
      dp.swap(next);
    }
    double best = infinity;
    for (int a = 0; a < m; ++a) {
      double v = dp[a * m + radius] + beta * off(n - 1, a).sq();
      if (v < best) {
        best = v;
        idx[n - 1] = a;
      }
    }
    if (best >= infinity)
      return -1.;
    for (int k = n; k >= 2; --k) {
      idx[k - 2] = parent[k * m * m + idx[k - 1] * m + idx[k]];
      if (idx[k - 2] < 0)
        return -1.;
    }
    return best;
  };
  int passes = 0;
  double best;
  do {
    best = minimize();
    ++passes;
    if (best < 0)
      return -1;
    if (mode != 4 && mode != 5)
      break;
    int before = touched;
    for (int row = 0; row < 2 * n - 1; row++)
      if (!keep[row]) {
        int j = row / 2 + 1;
        int a = idx[j] + (row % 2 ? 0 : idx[j - 1]);
        if (risk(state(row, a), target) > 0)
          fill(row);
      }
    if (touched == before)
      break;
  } while (true);
  for (int j = 0; j <= n; j++)
    out[j] = {q[j].p + off(j, idx[j]), q[j].a};
  stats[0] = best;
  stats[1] = passes;
  stats[2] = touched;
  return 0;
}
