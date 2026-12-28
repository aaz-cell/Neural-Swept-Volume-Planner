#include "search.h"
namespace four {
// Dual threshold classification. Do not spend a uniform error budget far away.
extern "C" void threshold4(Map4 *m, Small *net, int n, double *x, int seed,
                           double *out) {
  for (int i = 0; i < n; i++, x += 24, out += 9) {
    auto clock = Clock::now();
    Input a(x);
    Minimum b{*m, a.p, a.o, a.l, a.h};
    if (seed)
      b.run(seed, *net);
    double speed = a.p.speed(m->geo->s->radius) * (a.h - a.l);
    struct Leaf {
      double l, h, lb;
      bool operator<(const Leaf &z) const { return lb > z.lb; }
    };
    std::priority_queue<Leaf> queue;
    auto add = [&](double l, double h) {
      double v = b.value((l + h) * .5);
      queue.push({l, h, v - speed * (h - l) * .5 - 1e-9});
    };
    int counts = b.calls;
    add(0, 1);
    auto ambiguous = [&]() {
      return b.d > 0 && queue.top().lb <= (b.d > .09 ? .09 : 0.);
    };
    while (ambiguous() && b.calls < 4096) {
      auto w = queue.top();
      queue.pop();
      double mid = (w.l + w.h) * .5;
      add(w.l, mid);
      add(mid, w.h);
    }
    double z[] = {b.d,
                  b.u,
                  queue.top().lb,
                  double(b.calls),
                  double(ambiguous()),
                  double(counts),
                  b.feature * 1000,
                  b.net * 1000,
                  ms(clock) * 1000};
    std::copy(z, z + 9, out);
  }
}
} // namespace four
