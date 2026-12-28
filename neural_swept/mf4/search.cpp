#include "search.h"
namespace four {
extern "C" Small *weights4(const char *path) {
  auto m = new Small;
  if (m->load(path))
    return m;
  delete m;
  return nullptr;
}
extern "C" void bench4(Map4 *m, int n, double *x, int method, Small *net,
                       Model *old, double *out) {
  for (int i = 0; i < n; i++, x += 24, out += 14) {
    auto tick = Clock::now();
    Input a(x);
    Minimum b{*m, a.p, a.o, a.l, a.h};
    b.run(method, *net, old);
    double row[] = {b.d,
                    b.u,
                    b.raw,
                    b.initial,
                    b.sd,
                    b.st,
                    double(b.calls),
                    double(b.steps),
                    double(b.back),
                    b.gap,
                    b.feature * 1000,
                    b.net * 1000,
                    ms(tick) * 1000,
                    a.p.speed(m->geo->s->radius)};
    std::copy(row, row + 14, out);
  }
}
} // namespace four
