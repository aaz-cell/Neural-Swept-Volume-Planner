#include "world.h"
namespace four {
extern "C" Map4 *init4(mf3::Geometry *g) { return new Map4(g); }
extern "C" void samples4(Map4 *m, int n, double *x, double *out) {
  for (int i = 0; i < n; i++, x += 24, out += 43) {
    Input a(x);
    bool ok = true;
    V grad;
    for (int j = 0; j <= 32; j++) {
      V z = body(a.p.at(a.l + (a.h - a.l) * j / 32), a.o);
      if (j % 4 == 0)
        out[j / 4] = m->at(z, grad, ok);
      out[9 + j] =
          queryPolygonSignedDistance(m->geo->s->bodyPoly, z).signed_distance;
    }
    out[42] = ok;
  }
}
extern "C" void geom4(Map4 *m, int n, double *x, double *y) {
  auto &s = *m->geo->s;
  for (int i = 0; i < n; i++, x += 2, y += 17) {
    V z = Eigen::Map<V>(x);
    auto hit = queryPolygonSignedDistance(s.bodyPoly, z);
    auto save = [&](int k, double d, V g) {
      y[k * 3] = d;
      Eigen::Map<V>(y + k * 3 + 1) = g;
    };
    save(4, hit.signed_distance, hit.gradient);
    double best = INFINITY;
    Hit outer;
    for (int k = 0; k < 8; k++) {
      for (auto &poly : s.cells[k]) {
        auto h = queryPolygonSignedDistance(poly, z);
        if (h.signed_distance < best) {
          best = h.signed_distance;
          save(0, best, h.gradient);
          y[15] = originalEdge(s.bodyPoly, h.closest_point) < 0;
        }
      }
      auto w = boundary(m->edges, k, Q::Zero(), z);
      if (w.d < outer.d)
        outer = w;
    }
    bool ok = true;
    V g;
    double d = m->at(z, g, ok);
    save(1, d, g);
    y[16] = ok;
    save(2, outer.d, outer.g);
    double sign = hit.inside ? -1 : 1;
    save(3, outer.d * sign, sign * outer.g);
  }
}
// End conditions are rows [position, velocity, acceleration]. Coefficients are
// ascending.
extern "C" void spline4(int n, double *dt, double *bc, double *q, double *cf,
                        double *jac, double *grad) {
  minco::MINCO_S3NU s;
  Eigen::Map<Vec> T(dt, n);
  Eigen::Map<M> P(q, n - 1, 3), b(bc, 6, 3), C0(cf, n * 6, 3);
  s.setConditions(b.topRows(3).transpose(), b.bottomRows(3).transpose(), n);
  s.setParameters(P.transpose(), T);
  C0 = s.getCoeffs();
  double energy;
  s.getEnergy(energy);
  grad[0] = energy;
  Eigen::MatrixX3d dc;
  Vec dT;
  Eigen::Matrix3Xd g;
  Vec gt;
  dc.resize(6 * n, 3);
  dT.resize(n);
  s.getEnergyPartialGradByCoeffs(dc);
  s.getEnergyPartialGradByTimes(dT);
  s.propogateGrad(dc, dT, g, gt);
  Eigen::Map<M>(grad + 1, n - 1, 3) = g.transpose();
  Eigen::Map<Vec>(grad + 1 + (n - 1) * 3, n) = gt;
  if (!jac)
    return;
  Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> J(jac, n * 6,
                                                               n - 1);
  s.setConditions(Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero(), n);
  for (int i = 0; i < n - 1; i += 3) {
    int h = std::min(3, n - 1 - i);
    Eigen::Matrix3Xd a = Eigen::Matrix3Xd::Zero(3, n - 1);
    a.block(0, i, h, h).setIdentity();
    s.setParameters(a, T);
    J.middleCols(i, h) = s.getCoeffs().leftCols(h);
  }
}
} // namespace four
