#pragma once
#include "../mf3/contacts.cpp"
namespace four {
using namespace mf3;
using namespace isweep_planner;
struct Map4 {
  mf3::Geometry *geo;
  static constexpr int side = 385;
  std::vector<float> grid;
  World edges;
  Map4(mf3::Geometry *g) : geo(g), grid(side * side), edges(g) {
    for (int i = 0; i < side; i++)
      for (int j = 0; j < side; j++)
        grid[i * side + j] =
            queryPolygonSignedDistance(g->s->bodyPoly, V(i - 192, j - 192) / 80)
                .signed_distance;
  }
  double at(V q, V &grad, bool &ok) const {
    q = q * 80 + V::Constant(192);
    if (!(q.minCoeff() >= 0 && q.maxCoeff() < side - 1)) {
      ok = false;
      grad.setZero();
      return 3;
    }
    int i = q.x(), j = q.y();
    double f = q.x() - i, h = q.y() - j;
    auto a = &grid[i * side + j];
    double cross = a[side + 1] - a[1] - a[side] + a[0];
    grad = 80 * V(a[side] - a[0] + h * cross, a[1] - a[0] + f * cross);
    return a[0] + (a[side] - a[0]) * f + (a[1] - a[0]) * h + cross * f * h;
  }
};
} // namespace four
