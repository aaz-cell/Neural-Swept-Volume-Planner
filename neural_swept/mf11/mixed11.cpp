// Separate library for arbitrary oriented boxes and heterogeneous disc sets.
// Build as its own translation unit. The frozen grid binary is unchanged.
#include "solid11.cpp"
namespace mf11 {
struct Rect11 {
  Pose center;
  V half;
};
static_assert(sizeof(Rect11) == 5 * sizeof(double));

struct Mixed11 {
  std::vector<V> body;
  std::vector<Rect11> rect;
  std::vector<Pose> disc; // (center, radius)
  Poly work;
  explicit Mixed11(const V *v, int n, const Rect11 *a, int m, const Pose *b,
                   int k)
      : body(v, v + n), rect(a, a + m), disc(b, b + k), work(n) {
    double twice = 0;
    V last = body.back();
    for (auto x : body) {
      twice += last.left().dot(x);
      last = x;
    }
    work.ccw = twice > 0;
  }
  void query(Pose p, Hit *hits) {
    int i = 0;
    for (auto &box : rect) {
      const Pose &q = box.center;
      work.reset(body, {Rot(-q.a)(p.p - q.p), p.a - q.a});
      auto z = work.rect({box.half * (-1.), box.half});
      z.id = i;
      z.n = Rot(q.a)(z.n);
      z.b = q.p + Rot(q.a)(z.b);
      z.o = q.p + Rot(q.a)(z.o);
      z.yaw = z.n.dot((z.b - p.p).left());
      hits[i++] = z;
    }
    if (!disc.empty())
      work.reset(body, p);
    for (auto &d : disc) {
      auto z = work.disc(d.p, d.a);
      z.id = i;
      z.yaw = z.n.dot((z.b - p.p).left());
      hits[i++] = z;
    }
  }
};
} // namespace mf11
extern "C" void mixed11(const V *v, int n, const Rect11 *a, int m,
                        const Pose *b, int k, const Pose *p, int count,
                        Hit *hits) {
  Mixed11 env(v, n, a, m, b, k);
  for (int i = 0; i < count; i++)
    env.query(p[i], hits + size_t(i) * (m + k));
}
