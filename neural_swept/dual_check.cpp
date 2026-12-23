// 在独立动态库中复用线上完整批推理和五点梯度。
#include <isweep_planner/swept_distance/shared.h>
using namespace isweep_planner::swept;
extern "C" int check(const char *file, double *poly, int n, double *input,
                     int rows, double *out) {
  Polygon p;
  for (int i = 0; i < n; i++)
    p.emplace_back(poly[i * 2], poly[i * 2 + 1]);
  SharedMLP net;
  if (!net.load(file, p))
    return 0;
  std::vector<Feature> features(rows);
  for (int i = 0; i < rows; i++, input += 10) {
    Window w{Eigen::Map<Q>(input), Eigen::Map<Q>(input + 3), input[6],
             input[7]};
    std::array<Q, 5> q;
    for (int j = 0; j < 5; j++)
      q[j] = w.pose(w.l + (w.h - w.l) * j / 4);
    features[i].encode(p, V(input[8], input[9]), q, descriptor(p),
                       net.direct());
  }
  auto result = net.batch(features, false);
  for (int i = 0; i < rows; i++, out += 8) {
    auto &r = result[i];
    auto &f = features[i];
    V g = V::Zero();
    for (int j = 0; j < 5; j++)
      g += R(f.pose[j].z()) * (r.gradient.segment<2>(3 * j).cast<double>() +
                               r.gradient[3 * j + 2] * f.normal[j]);
    out[0] = r.d;
    out[1] = r.volume;
    out[2] = g.x();
    out[3] = g.y();
    out[4] = r.valid;
    out[5] = r.timeFraction;
    out[6] = net.route(f);
    // 合成轨迹使用 H(u)，其最大导数为 1.875。
    double radius = 0;
    for (auto &v : p)
      radius = std::max(radius, v.norm());
    double *x = input - 10 * (rows - i);
    Q delta = Eigen::Map<Q>(x + 3) - Eigen::Map<Q>(x);
    double pad = .09 + 1.875 *
                           (xy(delta).norm() + radius * std::abs(delta.z())) *
                           (x[7] - x[6]) / 8;
    out[7] = net.route(f, pad + 1e-5);
  }
  return 1;
}
