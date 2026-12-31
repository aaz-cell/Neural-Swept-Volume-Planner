// Test-only entry points. Regular libraries do not export interval internals.
#include "dyadic11.cpp"
extern "C" int trig_test11(std::int64_t z, std::int64_t *out) {
  try {
    proof::A s, c;
    proof::trig(z, s, c);
    out[0] = s.l;
    out[1] = s.h;
    out[2] = c.l;
    out[3] = c.h;
    return 1;
  } catch (...) {
    return 0;
  }
}
extern "C" int basis_test11(const double *c, double t, int d,
                            std::int64_t *out) {
  try {
    auto p = proof::controls(c, t, d);
    for (auto &block : p)
      for (auto &v : block) {
        *out++ = v.l;
        *out++ = v.h;
      }
    return 1;
  } catch (...) {
    return 0;
  }
}
