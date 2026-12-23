// 单独链接此程序。任何试图在特征提取或推理中查询真实 SDF 的行为均使测试失败。
#include <iostream>
#include <isweep_planner/swept_distance/shared.h>
#include <stdexcept>
using namespace isweep_planner;
using namespace isweep_planner::swept;

PolygonSdfQuery isweep_planner::queryPolygonSignedDistance(const Polygon &,
                                                           const V &) {
  throw std::logic_error("unexpected polygon SDF");
}

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::ifstream f(argv[1]);
  std::string tag;
  if (!(f >> tag) ||
      (tag != "NS_DIRECT_10_96_v1" && tag != "NS_REGION_10_48_v1"))
    return 2;
  int tested[2] = {}, count = 0;
  double worst = 0;
  for (int s = 0; s < 4; s++) {
    int n;
    if (!(f >> n) || n < 3 || n > 256)
      return 2;
    Polygon poly(n);
    for (auto &v : poly)
      f >> v.x() >> v.y();
    double code;
    for (int j = 0; j < (tag == "NS_REGION_10_48_v1" ? 8 * 55 : 96); j++)
      f >> code;
    SharedMLP net;
    if (!net.load(argv[1], poly) || !net.direct())
      return 2;
    auto desc = descriptor(poly);
    std::array<Q, 5> q;
    for (int k = 0; k < 5; k++)
      q[k] = Q(.035 * k, -.012 * k, .07 * k);
    for (int i = 0; i < 8; i++) {
      V o(.095 * i, .04);
      int fixed = -1;
      auto encode = [&]() {
        Feature a;
        a.encode(poly, o, q, desc, net.direct());
        if (net.regional()) {
          if (fixed < 0)
            fixed = net.route(a);
          a.region = fixed;
        }
        return a;
      };
      std::vector<Feature> rows{encode()};
      const double eps = .00025;
      for (auto &pose : q)
        for (int j = 0; j < 3; j++) {
          double x = pose[j];
          pose[j] = x + eps;
          rows.push_back(encode());
          pose[j] = x - eps;
          rows.push_back(encode());
          pose[j] = x;
        }
      auto results = net.batch(rows, true);
      auto &r = results[0];
      if (!r.valid)
        return 3;
      bool inside = r.d < 0;
      tested[inside]++;
      auto value = [&](int k) {
        return inside ? results[k].volume : results[k].d;
      };
      for (int k = 0; k < 5; k++) {
        V g = R(q[k].z()) * r.gradient.segment<2>(3 * k).cast<double>();
        V d = o - xy(q[k]);
        Q analytic(-g.x(), -g.y(), g.x() * d.y() - g.y() * d.x());
        for (int j = 0; j < 3; j++) {
          int m = 1 + 2 * (3 * k + j);
          double numeric = (value(m) - value(m + 1)) / (2 * eps);
          if (!std::isfinite(numeric))
            return 4;
          worst = std::max(worst, std::abs(numeric - analytic[j]));
          count++;
        }
      }
    }
  }
  std::cout << "outside=" << tested[0] << " inside=" << tested[1]
            << " derivatives=" << count << " max_abs_error=" << worst
            << std::endl;
  return tested[0] && tested[1] && worst < .01 ? 0 : 1;
}
