// Diagnostic profile. No replayed clock is used to label an online solution.
#define MF11_TRACE_PHASE
#include "phase11.cpp"
extern "C" int stencil_cost11(Scene *s, int sy, int sx, int gy, int gx, int k,
                              int factor, Pose *out, int limit, double *stats) {
  using namespace mf11::stripes;
  if (!s || s->discs || k < 1 || k > 64 || factor < 1 || factor > 7 ||
      factor % 2 == 0 || !out || limit <= 0 || !stats ||
      s->rows > 20000 / factor || s->cols > 20000 / factor || s->r < .01 ||
      s->r > 1. || unsigned(sy) >= unsigned(s->rows) ||
      unsigned(sx) >= unsigned(s->cols) || unsigned(gy) >= unsigned(s->rows) ||
      unsigned(gx) >= unsigned(s->cols))
    return -2;
  try {
    auto tic = Timer::now();
    Plane graph(*s, factor, k, 20.);
    graph.upgraded = true;
    graph.diagonal = true;
    graph.build();
    auto search = Timer::now();
    const int b = factor / 2;
    int n = graph.path(sy * factor + b, sx * factor + b, gy * factor + b,
                       gx * factor + b, out, limit);
    auto end = Timer::now();
    for (int i = 0; i < 2; i++) {
      stats[i] = graph.stamp_cost[i] * 1e3;
      stats[i + 2] = graph.erode_cost[i] * 1e3;
    }
    stats[4] = std::chrono::duration<double, std::milli>(end - search).count();
    stats[5] = std::chrono::duration<double, std::milli>(end - tic).count();
    stats[6] = graph.intersections;
    stats[7] = graph.visited;
    stats[8] = graph.tests;
    stats[9] = graph.nruns;
    stats[10] = std::count(graph.priced.begin(), graph.priced.end(), true);
    return n;
  } catch (const Late &) {
    return -1;
  } catch (...) {
    return -2;
  }
}
