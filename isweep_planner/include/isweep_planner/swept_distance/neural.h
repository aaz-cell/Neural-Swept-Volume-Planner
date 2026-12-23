#pragma once
#include "oracle.h"
namespace isweep_planner {
namespace swept {
// 导出文件按 PyTorch 行主序存储。固定 T
// 形模型，拒绝版本、轮廓、维度或数值异常。
class Neural final : public Oracle {
  Eigen::MatrixXd W[4];
  Eigen::VectorXd b[4];

public:
  bool load(const char *path, const Polygon &poly) {
    if (!path || poly.size() != 8)
      return false;
    std::ifstream f(path);
    std::string tag;
    if (!(f >> tag) || tag != "NS_T5_128_v1")
      return false;
    for (auto v : poly) {
      double x, y;
      if (!(f >> x >> y) || (V(x, y) - v).norm() > 1e-6)
        return false;
    }
    for (int i = 0; i < 4; i++) {
      int m = i == 3 ? 1 : 128, n = i == 0 ? 10 : 128;
      W[i].resize(m, n);
      b[i].resize(m);
      for (int j = 0; j < m; j++)
        for (int k = 0; k < n; k++)
          if (!(f >> W[i](j, k)))
            return false;
      for (int j = 0; j < m; j++)
        if (!(f >> b[i](j)))
          return false;
      if (!W[i].allFinite() || !b[i].allFinite() ||
          W[i].cwiseAbs().maxCoeff() > 100 || b[i].norm() > 100)
        return false;
    }
    return (f >> tag) && tag == "END" && !(f >> tag);
  }
  Answer query(const Window &w, V o) const override {
    auto t = Clock::now();
    Answer r;
    r.u = NAN;
    auto done = [&]() {
      r.elapsed = ms(t);
      return r;
    };
    if (W[0].size() == 0 || std::abs(w.b.z() - w.a.z()) > 1.45 ||
        xy(w.b - w.a).norm() > .65)
      return done();
    Eigen::VectorXd z(10), deriv[3];
    for (int i = 0; i < 5; i++) {
      V v = body(w.pose(w.l + (w.h - w.l) * i / 4), o);
      if (v.norm() > .85)
        return done();
      z.segment<2>(2 * i) = v / .3;
    }
    for (int i = 0; i < 3; i++) {
      Eigen::VectorXd x = W[i] * z + b[i];
      Eigen::ArrayXd s = 1 / (1 + (-x.array()).exp());
      deriv[i] = s * (1 + x.array() * (1 - s));
      z = x.array() * s;
    }
    r.d = W[3].row(0).dot(z) + b[3](0);
    Eigen::VectorXd grad = W[3].transpose();
    for (int i = 2; i >= 0; i--)
      grad = (W[i].transpose() * grad.cwiseProduct(deriv[i])).eval();
    for (int i = 0; i < 5; i++) {
      double u = w.l + (w.h - w.l) * i / 4;
      pullback(r, w.pose(u), o, grad.segment<2>(2 * i) / .3, u);
    }
    r.valid = std::abs(r.d) < .8 && r.ga.allFinite() && r.gb.allFinite() &&
              r.go.norm() < 5;
    return done();
  }
};
} // namespace swept
} // namespace isweep_planner
