#define MF11_RUN_DISTANCE second_distance::RunDistance
#define fused11 runs11
#include "fused11.cpp"
extern "C" int rows11(const unsigned char *map, int h, int w, double pitch,
                      const double *body, int n, const double *p, int poses,
                      double *out) {
  second_distance::RunDistance grid{
      map, h, w, pitch, false, std::vector<second_distance::Edge>(n)};
  for (int i = 0; i < poses; i++) {
    out[i] = grid.one(p[3 * i], p[3 * i + 1], p[3 * i + 2], body, n);
    if (!std::isfinite(out[i]))
      return 0;
  }
  return 1;
}
