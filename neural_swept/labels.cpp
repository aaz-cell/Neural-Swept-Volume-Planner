#include <isweep_planner/swept_distance/oracle.h>
using namespace isweep_planner::swept;
// 按行批量标注，输入
// a,b,l,h,ox,oy，输出距离、时间、世界梯度、两端梯度及粗筛结果。
extern "C" void labels(double *polygon, int m, double *input, int rows, int n,
                       double *out) {
  Polygon p;
  for (int i = 0; i < m; i++)
    p.emplace_back(polygon[2 * i], polygon[2 * i + 1]);
  Geometry g(p, n, 24);
  for (int i = 0; i < rows; i++, input += 10, out += 11) {
    Window w{Eigen::Map<Q>(input), Eigen::Map<Q>(input + 3), input[6],
             input[7]};
    V o(input[8], input[9]);
    auto r = g.query(w, o);
    out[0] = r.d;
    out[1] = r.u;
    Eigen::Map<V>(out + 2) = r.go;
    Eigen::Map<Q>(out + 4) = r.ga;
    Eigen::Map<Q>(out + 7) = r.gb;
    out[10] = screen(p, w, o, .05, 6, nullptr);
  }
}

#include <isweep_planner/swept_distance/neural.h>
// 批量导出测试复用规划器的 C++ 推理及解析梯度。
extern "C" int infer(const char *file, double *polygon, double *input, int rows,
                     double *out) {
  Polygon p;
  for (int i = 0; i < 8; i++)
    p.emplace_back(polygon[2 * i], polygon[2 * i + 1]);
  Neural net;
  if (!net.load(file, p))
    return 0;
  for (int i = 0; i < rows; i++, input += 10, out += 10) {
    Window w{Eigen::Map<Q>(input), Eigen::Map<Q>(input + 3), input[6],
             input[7]};
    auto r = net.query(w, V(input[8], input[9]));
    out[0] = r.d;
    out[1] = r.valid;
    Eigen::Map<V>(out + 2) = r.go;
    Eigen::Map<Q>(out + 4) = r.ga;
    Eigen::Map<Q>(out + 7) = r.gb;
  }
  return 1;
}
// 离线独立计算离散位姿下多边形到闭栅格方块的无符号间距，交叠返回零。
// 两多边形分离时最近对中至少有一个顶点，另检查边相交和包含。
extern "C" void clearance(double *poly, int m, double *poses, int n,
                          double *cells, int count, double size, double *out) {
  Polygon p(m);
  double radius = 0;
  for (int i = 0; i < m; i++)
    radius = std::max(radius, Eigen::Map<V>(poly + 2 * i).norm());
  for (int j = 0; j < n; j++) {
    Q q = Eigen::Map<Q>(poses + j * 3);
    for (int i = 0; i < m; i++)
      p[i] = R(q.z()) * Eigen::Map<V>(poly + 2 * i) + xy(q);
    double best = 1e20;
    for (int k = 0; k < count; k++) {
      V o = Eigen::Map<V>(cells + 2 * k);
      if ((o - xy(q)).norm() > best + radius + size)
        continue;
      for (int x : {-1, 1})
        for (int y : {-1, 1})
          best = std::min(
              best, std::max(0., isweep_planner::queryPolygonSignedDistance(
                                     p, o + V(x, y) * size * .5)
                                     .signed_distance));
      for (int i = 0; i < m; i++) {
        V a = p[i] - o, d = p[(i + 1) % m] - p[i];
        best = std::min(
            best, (a.cwiseAbs() - V::Constant(.5 * size)).cwiseMax(0.).norm());
        double lo = 0, hi = 1;
        for (int t = 0; t < 2; t++) {
          if (std::abs(d[t]) < 1e-14) {
            if (std::abs(a[t]) > size * .5)
              hi = -1;
            continue;
          }
          double b = (-size * .5 - a[t]) / d[t], c = (size * .5 - a[t]) / d[t];
          lo = std::max(lo, std::min(b, c));
          hi = std::min(hi, std::max(b, c));
        }
        if (lo <= hi)
          best = 0;
      }
    }
    out[j] = best;
  }
}
