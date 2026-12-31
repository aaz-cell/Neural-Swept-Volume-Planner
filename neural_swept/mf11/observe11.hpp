// Online-only local features. Each midpoint is queried once, at the input pose.
// No map IDs, categorical shape names, or future trajectory states.
extern "C" void observe11(Scene *s, const Pose *q, const V *dir,
                          const double *t, int n, double *out) {
  double R = s->radius;
  for (int j = 0; j <= 2 * n; ++j) {
    int k = j / 2;
    Pose p = j % 2 ? (q[k] + q[k + 1]) * .5 : q[k];
    V v = dir[k], u = v.left() * (-1.);
    double *x = out + 14 * j;
    Hit h[2];
    s->query(p, R + .48, h, 2);
    double lo = 1e8, hi = -1e8;
    Rot rotate(p.a);
    for (V b : s->body) {
      double z = rotate(b).dot(v);
      lo = std::min(lo, z);
      hi = std::max(hi, z);
    }
    x[0] = (h[0].d - .09) / R;
    x[1] = h[0].n.dot(v);
    x[2] = h[0].n.dot(u);
    x[3] = h[0].yaw / R;
    x[4] = h[0].id == -10 ? 0 : (h[0].o - p.p).dot(v) / R;
    x[5] = h[0].id == -10 ? 0 : (h[0].o - p.p).dot(u) / R;
    x[6] = (h[1].d - .09) / R;
    x[7] = h[1].n.dot(v);
    x[8] = h[1].n.dot(h[0].n);
    x[9] = lo / R;
    x[10] = hi / R;
    x[11] = .09 / R;
    int a = std::min(k, n - 1);
    x[12] = (q[a + 1].p - q[a].p).dot(v) / R;
    x[13] = t[a] * .5;
  }
}
