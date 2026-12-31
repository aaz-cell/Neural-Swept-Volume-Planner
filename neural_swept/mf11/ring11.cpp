#define MF11_RING
#define MF11_CAP_TRACE
#ifdef MF11_CLIP_TURN
#define rowrequest11 shell11
#define Demand ShellDemand
#define RingDemand ShellDemand
#define match_masks11 match_shell11
#else
#define rowrequest11 ring11
#define Demand RingDemand
#endif
#include "rowrequest11.cpp"
#undef Demand
#undef rowrequest11

// Reference check independent of planning: compare every individual offset
// in the joint template, including the final rotation crossing 2*pi.
extern "C" int match_masks11(Scene *s, int factor, int k, double *values) {
  using namespace mf11::stripes;
  if (!s || !values || factor < 1 || factor > 7 || k < 4 || k > 64)
    return -2;
  try {
    RingDemand graph(*s, factor, k, 30.);
    auto mark = [](const std::vector<Link> &links,
                   std::vector<unsigned char> &mask) {
      for (const auto &r : links) {
        for (int x = r.lo; x < r.hi; x++)
          mask.at((r.y + 128) * 257 + x + 128) = 1;
      }
    };
    std::fill_n(values, 6, 0.);
    for (int a = 0; a < k; ++a) {
      std::vector<unsigned char> endpoints(257 * 257), turn(endpoints),
          extra(endpoints);
      mark(graph.position_mask(a), endpoints);
      mark(graph.position_mask((a + 1) % k), endpoints);
      mark(graph.mask(a, true), turn);
      mark(graph.remainder(a), extra);
      for (size_t i = 0; i < endpoints.size(); i++) {
        if (extra[i] != (turn[i] && !endpoints[i]))
          return a + 1;
        values[0] += endpoints[i];
        values[1] += turn[i];
        values[2] += extra[i];
        if (endpoints[i] && !turn[i])
          ++values[3];
      }
      values[4] += std::find(extra.begin(), extra.end(), 1) != extra.end();
      ++values[5];
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
