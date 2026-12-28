#pragma once
#include "oracle.h"
#include <array>
namespace isweep_planner {
namespace swept {
// 每列一个点。直接模型只使用五个相对坐标，旧版另用局部 SDF
// 和包围盒，双输出单位米。
struct Feature {
  std::array<Q, 5> pose;
  std::array<V, 5> local, normal;
  Eigen::Matrix<float, 19, 1> z;
  int region = -1, alternate = -1;
  int anchor = 0;
  double base = 1e20;
  bool inDomain = true;
  void encode(const Polygon &p, V o, const std::array<Q, 5> &q,
              const Eigen::Vector4f &shape, bool direct = false) {
    region = alternate = -1;
    base = direct ? 0. : 1e20;
    inDomain = true;
    z.setZero();
    pose = q;
    z.tail<4>() = shape;
    for (int i = 0; i < 5; i++) {
      local[i] = body(q[i], o);
      if (direct) {
        z.segment<2>(2 * i) = local[i].cast<float>();
        normal[i].setZero();
      } else {
        auto r = queryPolygonSignedDistance(p, local[i]);
        normal[i] = r.gradient;
        z.segment<3>(3 * i) << local[i].x(), local[i].y(), r.signed_distance;
        if (r.signed_distance < base) {
          base = r.signed_distance;
          anchor = i;
        }
      }
      if (local[i].norm() > 1.25 || std::abs(q[i].z() - q[0].z()) > 1.4 ||
          xy(q[i] - q[0]).norm() > .6)
        inDomain = false;
    }
  }
};
inline Eigen::Vector4f descriptor(const Polygon &p) {
  V a = p.front(), b = a;
  for (auto &v : p) {
    a = a.cwiseMin(v);
    b = b.cwiseMax(v);
  }
  Eigen::Vector4f z;
  z << a.cast<float>(), b.cast<float>();
  return z;
}
struct Estimate {
  double d, volume, timeFraction = NAN;
  int winner = -1;
  double spread = 0;
  bool disagreement = false;
  Eigen::Matrix<float, 19, 1> gradient;
  bool valid = false;
};
class SharedMLP {
  using Mat = Eigen::MatrixXf;
  Mat W[4];
  struct Region {
    V center, lo, hi;
    double radius;
    Eigen::Matrix<float, 48, 1> code;
    bool read(std::istream &f) {
      if (!(f >> center.x() >> center.y() >> radius >> lo.x() >> lo.y() >>
            hi.x() >> hi.y()))
        return false;
      for (int j = 0; j < 48; ++j)
        if (!(f >> code[j]))
          return false;
      return center.allFinite() && lo.allFinite() && hi.allFinite() &&
             (lo.array() <= hi.array()).all() && std::isfinite(radius) &&
             radius > 0 && code.allFinite() && code.norm() < 100;
    }
  };
  std::array<Region, 8> regions;
  bool top2_ = false;
  bool regional_ = false;
  bool direct_ = false;
  Eigen::VectorXf b[4];

public:
  int shapeIndex = -1;
  bool top2() const { return top2_; }
  bool regional() const { return regional_; }
  // 先用实体分区的外接圆和包围盒排除远点，再按训练时相同的最近中心规则路由。
  // pad 包含最近采样时刻的运动误差。禁用粗筛时也可独立评测任意查询。
  int route(const Feature &f, double pad = INFINITY,
            int *alternate = nullptr) const {
    if (!regional_)
      return -1;
    bool keep = !std::isfinite(pad);
    double best = INFINITY, second = INFINITY;
    int selected = -1, other = -1;
    for (int i = 0; i < 8; i++) {
      auto &r = regions[i];
      double bound = r.radius + pad;
      double nearest = INFINITY;
      for (auto &x : f.local) {
        double d = (x - r.center).squaredNorm();
        nearest = std::min(nearest, d);
        if (!keep && d <= bound * bound &&
            (x - r.hi).cwiseMax(r.lo - x).cwiseMax(0.).squaredNorm() <=
                pad * pad)
          keep = true;
      }
      if (nearest < best) {
        second = best;
        other = selected;
        best = nearest;
        selected = i;
      } else if (nearest < second) {
        second = nearest;
        other = i;
      }
    }
    if (alternate)
      *alternate = other;
    return keep ? selected : -1;
  }
  bool direct() const { return direct_; }
  bool load(const char *file, const Polygon &p) {
    if (!file)
      return false;
    std::ifstream f(file);
    std::string version;
    bool match = false;
    if (!(f >> version))
      return false;
    top2_ = version == "NS_TOP2_10_48_v1";
    regional_ = top2_ || version == "NS_REGION_10_48_v1";
    direct_ = regional_ || version == "NS_DIRECT_10_96_v1";
    if (!direct_ && version != "NS_DUAL_19_48_v2")
      return false;
    for (int k = 0; k < 4; k++) {
      int n;
      if (!(f >> n) || n < 3 || n > 256)
        return false;
      Polygon shape(n);
      for (auto &v : shape)
        if (!(f >> v.x() >> v.y()) || !v.allFinite())
          return false;
      Eigen::VectorXf code(96);
      std::array<Region, 8> patches;
      if (regional_) {
        for (auto &r : patches)
          if (!r.read(f))
            return false;
      } else if (direct_) {
        for (int j = 0; j < 96; j++)
          if (!(f >> code[j]))
            return false;
        if (!code.allFinite() || code.norm() > 100)
          return false;
      }
      if (n == int(p.size()))
        for (int start = 0; start < n; start++)
          for (int dir : {-1, 1}) {
            bool ok = true;
            for (int j = 0; j < n; j++)
              if ((shape[(start + dir * j + n) % n] - p[j]).norm() > 1e-5)
                ok = false;
            if (ok && regional_)
              regions = patches;
            else if (ok && direct_)
              b[0] = code;
            if (ok)
              shapeIndex = k;
            match |= ok;
          }
    }
    if (!match)
      return false;
    int hidden = direct_ ? 3 : 2, width = direct_ && !regional_ ? 96 : 48;
    for (int i = 0; i <= hidden; i++) {
      int m = i == hidden ? (regional_ ? 3 : 2) : width,
          n = i == 0 ? (direct_ ? 10 : 19) : width;
      W[i].resize(m, n);
      b[i].resize(m);
      if (regional_ && i == 0)
        b[i].setZero();
      for (int j = 0; j < m; j++)
        for (int k = 0; k < n; k++)
          if (!(f >> W[i](j, k)))
            return false;
      if (!direct_ || i != 0)
        for (int j = 0; j < m; j++)
          if (!(f >> b[i][j]))
            return false;
      if (!W[i].allFinite() || !b[i].allFinite() ||
          W[i].cwiseAbs().maxCoeff() > 100 || b[i].norm() > 100)
        return false;
    }
    return (f >> version) && version == "END" && !(f >> version);
  }
  // 内部穿透用并集距离，其他点用瞬时最小值。仅旧版使用几何锚点梯度。
  std::vector<Estimate> batch(const std::vector<Feature> &rows,
                              bool useVolume = true) const {
    if (!top2_ || rows.empty())
      return decode(rows, useVolume);
    std::vector<Feature> pair;
    pair.reserve(2 * rows.size());
    for (auto &row : rows) {
      int first = row.region, other = row.alternate;
      if (first < 0 || other < 0)
        first = route(row, INFINITY, &other);
      pair.push_back(row);
      pair.back().region = first;
      pair.push_back(row);
      pair.back().region = other;
    }
    auto all = decode(pair, useVolume);
    std::vector<Estimate> result;
    result.reserve(rows.size());
    for (size_t k = 0; k < all.size(); k += 2) {
      auto &a = all[k], &b = all[k + 1];
      // 时间、并集距离和梯度必须与最小瞬时距离来自同一候选。
      size_t win = k + (b.d < a.d);
      Estimate r = all[win];
      r.winner = pair[win].region;
      r.spread = std::abs(a.d - b.d);
      r.disagreement = r.spread > .03;
      r.valid = a.valid && b.valid && !r.disagreement;
      result.push_back(r);
    }
    return result;
  }

  // MF2 callers supply one explicit code per row. Never collapse the batch to Top-2.
  std::vector<Estimate> branches(const std::vector<Feature> &rows) const {
    return decode(rows, false);
  }

private:
  std::vector<Estimate> decode(const std::vector<Feature> &rows,
                               bool useVolume) const {
    int n = rows.size();
    std::vector<Estimate> out(n);
    if (!n)
      return out;
    const int dim = direct_ ? 10 : 19, hidden = direct_ ? 3 : 2;
    Mat z(dim, n), deriv[3];
    std::vector<int> selected(regional_ ? n : 0);
    for (int j = 0; j < n; j++) {
      z.col(j) = rows[j].z.head(dim) * (direct_ ? 4 : 2);
      if (regional_) {
        int id = rows[j].region;
        selected[j] = id >= 0 && id < 8 ? id : route(rows[j]);
        for (int k = 0; k < 5; k++)
          z.col(j).segment<2>(2 * k) -=
              4 * regions[selected[j]].center.cast<float>();
      }
    }
    for (int i = 0; i < hidden; i++) {
      Mat x = (W[i] * z).colwise() + b[i];
      if (regional_ && i == 0)
        for (int j = 0; j < n; j++)
          x.col(j) += regions[selected[j]].code;
      Eigen::ArrayXXf s = 1 / (1 + (-x.array()).exp());
      deriv[i] = s * (1 + x.array() * (1 - s));
      z = x.array() * s;
    }
    Mat y = (W[hidden] * z).colwise() + b[hidden], grad(W[hidden].cols(), n);
    for (int j = 0; j < n; j++) {
      auto &r = out[j];
      if (regional_)
        r.timeFraction = 1. / (1. + std::exp(-double(y(2, j))));
      r.d = rows[j].base + (direct_ ? .1 : .025) * y(0, j);
      r.volume = rows[j].base + (direct_ ? .1 : .025) * y(1, j);
      grad.col(j) = W[hidden].row(useVolume && r.d < 0 ? 1 : 0).transpose();
    }
    for (int i = hidden - 1; i >= 0; i--)
      grad = (W[i].transpose() * grad.cwiseProduct(deriv[i])).eval();
    for (int j = 0; j < n; j++) {
      auto &r = out[j];
      if (direct_) {
        // 兼容优化器的 (x,y,SDF) 梯度布局。直接预测的链式缩放为 4 × 0.1。
        r.gradient.setZero();
        for (int k = 0; k < 5; k++)
          r.gradient.segment<2>(3 * k) = .4f * grad.col(j).segment<2>(2 * k);
        r.valid = (!regional_ || std::isfinite(r.timeFraction)) &&
                  rows[j].inDomain && std::isfinite(r.d) &&
                  std::isfinite(r.volume) && std::abs(r.d) < 2 &&
                  std::abs(r.volume) < 2 && r.gradient.allFinite() &&
                  r.gradient.norm() < 6;
        continue;
      }
      r.gradient = .05f * grad.col(j);
      r.gradient[3 * rows[j].anchor + 2] += 1;
      r.valid = rows[j].inDomain && std::abs(r.d - rows[j].base) < .1 &&
                std::abs(r.volume - rows[j].base) < .45 &&
                r.gradient.allFinite() && r.gradient.norm() < 6;
    }
    return out;
  }
};
} // namespace swept
} // namespace isweep_planner
