// A DAG of short spans on a lattice route. Consecutive translations are
// known to be valid primitives; every shortcut is certified separately.
namespace mf11 {
struct EdgeSearch {
  Scene &s;
  const Pose *p;
  int n, H, mode;
  double seconds;
  double effort = 0, saved = 0;
  using Clock = std::chrono::steady_clock;
  Clock::time_point start;
  std::vector<int> prev, edges;
  std::vector<double> dist, f;
  int checked = 0, bad = 0, passes = 0;
  EdgeSearch(Scene &scene, const Pose *poses, int len, int horizon, int select,
             double sec)
      : s(scene), p(poses), n(len), H(horizon), mode(select), seconds(sec),
        start(Clock::now()), prev(n, -1), edges(n * (H + 1), 0), dist(n),
        f(n * (H + 1)) {
    for (int j = 1; j < n; j++) {
      edges[id(j - 1, j)] = 1;
      for (int i = std::max(0, j - H); i < j; i++) {
        double d = (p[j].p - p[i].p).norm(), w = std::abs(p[j].a - p[i].a);
        f[id(i, j)] =
            std::max({.6, 1.875 * d / 1.2, 1.875 * w / 1.95,
                      std::sqrt(5.774 * d / 1.5), std::sqrt(5.774 * w / 4.3)});
      }
    }
  }
  int id(int i, int j) const { return j * (H + 1) + j - i; }
  bool ok(int i, int j) {
    int &z = edges[id(i, j)];
    if (z)
      return z > 0;
    ++checked;
    z = Lattice::check(s, p[i], p[j]) ? 1 : -1;
    if (z < 0)
      ++bad;
    return z > 0;
  }
  bool stop() const {
    return std::chrono::duration<double>(Clock::now() - start).count() >
           seconds;
  }
  void update(int j) {
    using Item = std::pair<double, int>;
    std::array<Item, 32> cand;
    const int first = std::max(0, j - H);
    int m = 0;
    double best = 1e100;
    for (int i = first; i < j; ++i) {
      int z = edges[id(i, j)];
      if (z < 0)
        continue;
      double cost = dist[i] + f[id(i, j)];
      if (mode == 0) {
        if (ok(i, j) && cost < best) {
          prev[j] = i;
          best = cost;
        }
      } else if (mode == 1)
        cand[m++] = {cost, i};
      else if (cost < best) {
        prev[j] = i;
        best = cost;
      }
    }
    if (mode == 1) {
      std::sort(cand.begin(), cand.begin() + m);
      for (int k = 0; k < m; ++k)
        if (ok(cand[k].second, j)) {
          prev[j] = cand[k].second;
          best = cand[k].first;
          break;
        }
    }
    dist[j] = best;
  }
  int run(int *out) {
    int first = 1;
    do {
      ++passes;
      for (int j = first; j < n; ++j) {
        if ((j & 31) == 0 && stop())
          return -1;
        update(j);
      }
      first = n;
      if (mode == 2) {
        for (int j = n - 1; j > 0; j = prev[j]) {
          if (!ok(prev[j], j))
            first = j;
          if ((checked & 63) == 0 && stop())
            return -1;
        }
      }
    } while (first < n);
    int k = 0;
    for (int j = n - 1; j >= 0; j = prev[j])
      out[k++] = j;
    return k;
  }
};
} // namespace mf11
extern "C" int reduce11(Scene *s, const Pose *q, int n, int h, int mode,
                        double sec, int *out, double *info) {
  if (n < 2 || n > 100000 || h < 2 || h > 32 || mode < 0 || mode > 2)
    return -2;
  EdgeSearch graph(*s, q, n, h, mode, sec);
  int k = graph.run(out);
  info[0] = graph.checked;
  info[1] = graph.bad;
  info[2] = graph.passes;
  info[3] = graph.dist.back();
  return k;
}
