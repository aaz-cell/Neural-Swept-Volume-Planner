#include "local.cpp"
#include <isweep_planner/swept_distance/motion_change.h>
namespace mf3 {
using Matrix = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>;
struct Model {
  Matrix W[3];
  Eigen::VectorXf b[3];
  Matrix x, h1, h2, d1, d2, out, g, z, dx;
  bool load(const char *file) {
    std::ifstream f(file);
    std::string magic, m;
    int dim, w;
    if (!(f >> magic >> m >> dim >> w) || magic != "MF3" || m != "E" ||
        dim != 9 || w != 24)
      return false;
    for (int k = 0; k < 3; k++) {
      W[k].resize(k == 2 ? 3 : w, k == 0 ? 9 : w);
      b[k].resize(W[k].rows());
      for (int i = 0; i < W[k].rows(); i++)
        for (int j = 0; j < W[k].cols(); j++)
          if (!(f >> W[k](i, j)))
            return false;
      for (int i = 0; i < b[k].size(); i++)
        if (!(f >> b[k][i]))
          return false;
    }
    return true;
  }
  void layer(const Matrix &input, int k, Matrix &h, Matrix &deriv) {
    h.noalias() = W[k] * input;
    h.colwise() += b[k];
    deriv = (1.f + (-h.array()).exp()).inverse();
    h.array() *= deriv.array();
    deriv.array() += h.array() * (1.f - deriv.array());
  }
  void forward() {
    layer(x, 0, h1, d1);
    layer(h1, 1, h2, d2);
    out.noalias() = W[2] * h2;
    out.colwise() += b[2];
  }
  void backward() {
    g = d2.array().colwise() * W[2].row(0).transpose().array();
    z.noalias() = W[1].transpose() * g;
    z.array() *= d1.array();
    dx.noalias() = W[0].transpose() * z;
    dx *= .12f;
  }
};
extern "C" Model *loadNet(const char *p) {
  auto m = new Model;
  if (!m->load(p)) {
    delete m;
    return nullptr;
  }
  return m;
}
struct Row {
  std::array<V, 9> grads;
  std::array<double, 9> samples;
  int index = 0;
  double base = INFINITY;
  bool valid = true;
  void build(Geometry &geo, const Input &r) {
    valid = true;
    base = INFINITY;
    index = 0;
    for (int j = 0; j < 9; j++) {
      auto q = r.p.at(r.l + (r.h - r.l) * j / 8);
      V g;
      samples[j] = geo.ras[r.k].at(body(q, r.o), g, valid);
      grads[j] = R(q.z()) * g;
      if (samples[j] < base) {
        base = samples[j];
        index = j;
      }
    }
  }
  void feed(Model &m, int i) {
    for (int j = 0; j < 9; j++)
      m.x(j, i) = 12 * (samples[j] - base);
  }
  void read(Model &m, int i, double *y, bool grid = false) const {
    double u = grid ? index / 8.
                    : std::clamp((index + double(m.out(1, i))) / 8, 0., 1.);
    y[0] = base + (grid ? 0 : .01 * m.out(0, i));
    y[1] = u;
    y[2] = grid ? 0 : .005 * std::log1p(std::exp(double(m.out(2, i))));
    y[3] = valid;
    double sum = grid ? 0 : m.dx.col(i).sum();
    V g = V::Zero();
    for (int j = 0; j < 9; j++) {
      double a = (grid ? 0 : m.dx(j, i)) + (index == j ? 1 - sum : 0);
      V v = grads[j] * a;
      y[6 + 2 * j] = v.x();
      y[7 + 2 * j] = v.y();
      g += v;
    }
    y[4] = g.x();
    y[5] = g.y();
  }
};
static thread_local std::vector<Row> tmp;
extern "C" void batch(Geometry *geo, Model *m, int n, double *x, double *y,
                      double *times) {
  auto tic = Clock::now();
  tmp.resize(n);
  m->x.resize(9, n);
  for (int i = 0; i < n; i++) {
    tmp[i].build(*geo, Input(x + i * 24));
    tmp[i].feed(*m, i);
  }
  times[0] = ms(tic);
  tic = Clock::now();
  m->forward();
  times[1] = ms(tic);
  tic = Clock::now();
  m->backward();
  for (int i = 0; i < n; i++)
    tmp[i].read(*m, i, y + i * 24);
  times[2] = ms(tic);
  tic = Clock::now();
  for (int i = 0; i < n; i++) {
    Input r(x + i * 24);
    auto a = query(*geo->s, r.k, r.p, r.o, r.l, r.h, 24);
    times[4] += a.d;
  }
  times[3] = ms(tic);
}
} // namespace mf3
