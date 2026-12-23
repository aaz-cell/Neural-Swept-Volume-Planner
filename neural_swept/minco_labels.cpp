// 离线重标注：系数按秒升幂排列，不复用合成轨迹的 H(u)。
#include <isweep_planner/swept_distance/oracle.h>
using namespace isweep_planner;
using namespace isweep_planner::swept;
extern "C" void annotate(double *vertices, int n, double *coeff, double l,
                         double h, double *points, int count, int steps,
                         double *out) {
  Polygon p;
  for (int i = 0; i < n; i++)
    p.emplace_back(vertices[2 * i], vertices[2 * i + 1]);
  auto pose = [&](double t) {
    Q q = Eigen::Map<Q>(coeff + 15);
    for (int k = 4; k >= 0; k--)
      q = t * q + Eigen::Map<Q>(coeff + 3 * k);
    return q;
  };
  for (int j = 0; j < count; j++, out += 4) {
    V o = Eigen::Map<V>(points + 2 * j);
    auto sdf = [&](double t) {
      return queryPolygonSignedDistance(p, body(pose(t), o));
    };
    auto r = search(Window{Q::Zero(), Q::Zero(), l, h}, steps, 24,
                    [&](double t) { return sdf(t).signed_distance; });
    out[0] = r.d;
    out[1] = (r.u - l) / (h - l);
    Eigen::Map<V>(out + 2) = R(pose(r.u).z()) * sdf(r.u).gradient;
  }
}
