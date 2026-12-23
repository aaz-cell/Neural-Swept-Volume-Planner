// 独立推理检查。以相对轨迹反构同一组局部坐标，保留世界梯度旋转。
#include <isweep_planner/swept_distance/shared.h>
#include <stdexcept>
using namespace isweep_planner;
using namespace isweep_planner::swept;
PolygonSdfQuery isweep_planner::queryPolygonSignedDistance(const Polygon &,
                                                           const V &) {
  throw std::logic_error("unexpected SDF");
}
extern "C" int check(const char *file, double *vertices, int n, double *inputs,
                     int count, double *out) {
  Polygon p;
  for (int i = 0; i < n; i++)
    p.emplace_back(vertices[i * 2], vertices[i * 2 + 1]);
  SharedMLP net;
  if (!net.load(file, p) || !net.top2())
    return 0;
  std::vector<Feature> rows(count);
  for (auto &f : rows) {
    std::array<Q, 5> q;
    for (int j = 0; j < 5; ++j) {
      double a = inputs[10 + j];
      V v = R(a) * Eigen::Map<V>(inputs + 2 * j);
      q[j] = Q(-v.x(), -v.y(), a);
    }
    f.encode(p, V::Zero(), q, descriptor(p), true);
    f.region = net.route(f, INFINITY, &f.alternate);
    inputs += 15;
  }
  auto estimates = net.batch(rows, false);
  for (int i = 0; i < count; i++, out += 10) {
    auto &e = estimates[i];
    auto &f = rows[i];
    V g = V::Zero();
    for (int j = 0; j < 5; j++)
      g += R(f.pose[j].z()) * e.gradient.segment<2>(3 * j).cast<double>();
    out[0] = e.d;
    out[1] = e.volume;
    out[2] = e.timeFraction;
    out[3] = g.x();
    out[4] = g.y();
    out[5] = f.region;
    out[6] = f.alternate;
    out[7] = e.winner;
    out[8] = e.disagreement;
    out[9] = e.valid;
  }
  return 1;
}
