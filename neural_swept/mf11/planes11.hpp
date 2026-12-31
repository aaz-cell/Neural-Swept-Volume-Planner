// Projection certificate optional in the online loop. Map frame, exact solids.
// At Bezier coefficient j: use first-order rotated vertices with a scalar
// remainder R/2 * (yaw_j-yaw_mid)^2. Jensen bounds the true remainder.
namespace mf11 {
struct Envelope {
  Scene &s;
  Pose mid;
  Curve centers;
  double error[6] = {};
  V lo{1e100, 1e100}, hi{-1e100, -1e100};
  double excursion = 0;
  Envelope(Scene &map, const Curve &ctrl, Pose pose) : s(map) {
    mid = {s.toLocal(pose.p - s.origin.p), pose.a - s.origin.a};
    s.poly.reset(s.body, mid);
    for (int j = 0; j < 6; ++j) {
      Pose c = {s.toLocal(ctrl[j].p - s.origin.p), ctrl[j].a - pose.a};
      centers[j] = c;
      error[j] = s.radius * .5 * c.a * c.a;
      excursion =
          std::max(excursion, (c.p - mid.p).norm() + s.radius * std::abs(c.a));
      V eps{error[j], error[j]};
      for (V w : s.poly.v) {
        V v = w - mid.p;
        V x = c.p + v + v.left() * c.a;
        lo = low(lo, x - eps);
        hi = high(hi, x + eps);
      }
    }
  }
  double above(V n) const {
    double gap = 1e100;
    for (V w : s.poly.v) {
      V v = w - mid.p;
      double a = n.dot(v), b = n.dot(v.left());
      for (int i = 0; i < 6; ++i) {
        const auto &c = centers[i];
        gap = std::min(gap, c.p.dot(n) + a + b * c.a - error[i]);
      }
    }
    return gap;
  }
  // A safe result is a proof for all solids. A hit is a true pose, but the
  // temporal bracket is not asserted to be entirely in violation.
  int prove(double threshold, Hit &w, double &upper) {
    const double need = threshold + 1e-8;
    int state = 1;
    auto check = [&](Hit z, int id, double projection) {
      upper = std::min(upper, z.d);
      if (z.d - excursion >= need)
        return;
      if (z.d >= threshold && above(z.n) - projection >= need)
        return;
      int flag = z.d < threshold ? 0 : -1;
      if (state == 1 || z.d < w.d) {
        z.id = id;
        z.yaw = z.n.dot((z.b - mid.p).left());
        z.n = s.toWorld(z.n);
        z.b = s.origin.p + s.toWorld(z.b);
        z.o = s.origin.p + s.toWorld(z.o);
        w = z;
      }
      state = flag;
    };
    auto far = [&](V a, V b) {
      double dx = std::max({0., a.x - hi.x, lo.x - b.x}),
             dy = std::max({0., a.y - hi.y, lo.y - b.y});
      return dx * dx + dy * dy >= need * need;
    };
    ++s.count.poses;
    if (s.rows > 0) {
      V size = {s.cols * s.r, s.rows * s.r};
      double wall[4] = {lo.x, size.x - hi.x, lo.y, size.y - hi.y};
      for (int j = 0; j < 4; j++)
        if (wall[j] < need) {
          ++s.count.pairs;
          auto z = s.poly.wall(j, size);
          check(z, -1 - j, z.o.dot(z.n));
          if (state == 0)
            return 0;
        }
      auto idx = [&](double x, int n) {
        return int(std::clamp(std::floor(x / s.r), 0., double(n)));
      };
      int y0 = idx(lo.y - need, s.rows), y1 = idx(hi.y + need, s.rows);
      int x0 = idx(lo.x - need, s.cols), x1 = idx(hi.x + need, s.cols);
      for (int i = y0; i <= y1 && i < s.rows; i++)
        for (int j = x0; j <= x1 && j < s.cols; j++) {
          int id = i * s.cols + j;
          if (!s.grid[id])
            continue;
          V a{j * s.r, i * s.r}, b{a.x + s.r, a.y + s.r};
          if (far(a, b))
            continue;
          ++s.count.pairs;
          if (s.discs) {
            V p = (a + b) * .5;
            auto z = s.poly.disc(p, s.r * .5);
            check(z, id, p.dot(z.n) + s.r * .5);
          } else {
            auto z = s.poly.rect({a, b});
            V support{z.n.x >= 0 ? b.x : a.x, z.n.y >= 0 ? b.y : a.y};
            check(z, id, support.dot(z.n));
          }
          if (state == 0)
            return 0;
        }
    } else {
      for (int i = 0; i < s.n; i++) {
        V p{s.dots[3 * i], s.dots[3 * i + 1]};
        double r = s.dots[3 * i + 2];
        V d{r, r};
        if (far(p - d, p + d))
          continue;
        ++s.count.pairs;
        auto z = s.poly.disc(p, r);
        check(z, i, p.dot(z.n) + r);
        if (state == 0)
          return 0;
      }
    }
    return state;
  }
};
struct AxisProof {
  Scene &s;
  int depth;
  int calls = 0;
  double upper = 1e100;
  Hit w{};
  double threshold = safe;
  int run(const Curve &b, int idx, double l, double r, int d) {
    Curve a, c;
    Pose p = split(b, a, c);
    if (!p.valid())
      return -2;
    Envelope env(s, b, p);
    Hit z;
    int code = env.prove(threshold, z, upper);
    ++calls;
    s.count.depth = std::max(s.count.depth, int64_t(d));
    if (code == 1)
      return 1;
    double t = .5 * (l + r);
    if (code == 0 || d >= depth || calls > 30000) {
      z.t = t;
      z.l = l;
      z.h = r;
      z.part = idx;
      w = z;
      return code;
    }
    ++s.count.splits;
    int u = run(a, idx, l, t, d + 1);
    return u == 1 ? run(c, idx, t, r, d + 1) : u;
  }
};
} // namespace mf11
extern "C" int planes11(Scene *s, const Curve *ctrl, const double *t, int n,
                        int depth, Hit *w, double *stats, int *all) {
  AxisProof proof{*s, depth};
  int status = 1;
  for (int i = 0; i < n; ++i) {
    ++s->count.segments;
    int code = proof.run(ctrl[i], i, 0, t[i], 0);
    if (all)
      all[i] = code;
    if (code != 1) {
      if (status == 1 || code < status) {
        *w = proof.w;
        status = code;
      }
      if (!all)
        break;
    }
  }
  // The bound is threshold-clipped. Full replay estimates a tighter value.
  stats[0] = status == 1 ? safe : -1e100;
  stats[1] = proof.upper;
  stats[2] = proof.calls;
  return status;
}

// Used only before the final pass to avoid approaching the threshold too
// closely while smoothing. This entry point cannot lower the 90 mm target.
extern "C" int reserve11(Scene *s, const Curve *b, int n, double margin,
                         int *out) {
  if (margin < safe || !std::isfinite(margin))
    return -1;
  for (int j = 0; j < n; j++) {
    AxisProof proof{*s, 11};
    proof.threshold = margin;
    ++s->count.segments;
    out[j] = proof.run(b[j], j, 0, 1, 0);
  }
  return n;
}
