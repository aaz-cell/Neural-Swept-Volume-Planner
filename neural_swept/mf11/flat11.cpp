#define MF11_FLAT
#include "cell11.cpp"
extern "C" int flat11(Scene *s, const Pose *q, int nq, int k, double weight,
                      int count, double sec, int mode, Pose *out, int cap,
                      double *info) {
  if (s->rows <= 0 || s->cols <= 0 || s->discs || k < 4 || k > 64 || nq < 2 ||
      cap < 2 || sec <= 0 || mode < 0 || mode > 7)
    return -2;
  try {
    mf11::CellArc edges(*s, k, 2);
    if (edges.radius > 31)
      return -2;
    edges.flat = mode & 1;
    edges.larger = mode & 2;
    edges.thin = mode & 4;
    if (edges.flat && (q[0].a != s->origin.a || q[nq - 1].a != s->origin.a))
      return -2;
    mf11::Lift engine(*s, 1, k, weight, count, sec, false);
    engine.edges = &edges;
    int code = engine.search(q, nq, out, cap);
    info[0] = engine.expanded;
    info[1] = engine.checks;
    info[2] = edges.transitions;
    info[3] = edges.failures;
    info[4] = edges.trials;
    return code;
  } catch (...) {
    return -2;
  }
}
