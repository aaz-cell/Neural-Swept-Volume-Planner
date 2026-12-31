#define MF11_CELL_ROUTE
#include "cell11.cpp"
namespace mf11 {
struct SolidGraph : CellArc {
  using CellArc::CellArc;
  bool edge(int r, int c, int a, int j) {
    // Same search distances, tie order and heading convention as Raster.
    // Reversing a pure rotation visits the same orientations.
    ++tested;
    return allow_step(r, c, a, r + dy[j], c + dx[j], a + (j == 8) - (j == 9),
                      {}, {});
  }
};
} // namespace mf11
extern "C" int traverse11(Scene *s, int sy, int sx, int gy, int gx, int k,
                          double yaw, int mode, Pose *out, int cap, double sec,
                          double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->discs || s->origin.a != yaw ||
      mode < 0 || mode > 2 || k < 1 || k > 64 ||
      s->rows * double(s->cols) * k > 5e7 ||
      unsigned(sy) >= unsigned(s->rows) || unsigned(sx) >= unsigned(s->cols) ||
      unsigned(gy) >= unsigned(s->rows) || unsigned(gx) >= unsigned(s->cols))
    return -2;
  try {
    mf11::SolidGraph graph(*s, k, mode);
    if (graph.radius > 31)
      return -2;
    int n = graph.by_stencil(graph, sy, sx, gy, gx, out, cap, sec);
    info[0] = graph.expanded;
    info[1] = graph.tested;
    info[2] = graph.prepriced;
    info[3] = graph.trials;
    info[4] = graph.wordcount;
    return n;
  } catch (...) {
    return -2;
  }
}
