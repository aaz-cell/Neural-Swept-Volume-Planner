// Independent proposals. The returned coefficient buffer is never a release.
// STOMP solver, rollout updates and smoothing are linked from unmodified
// upstream. Task, sampling scheme, units, pausing and cost callbacks below are
// ours. Use the same definitions and compiler switches as the native scene
// owner.
#include "solid11.cpp"
#include <Eigen/Dense>
#include <stomp/stomp.h>
#include <stomp/task.h>
#include <stomp/utils.h>
#include <console_bridge/console.h>
#include <lbfgs.hpp>
#include <memory>
#include <random>
#include <stdexcept>

namespace compare11 {
using Clock = std::chrono::steady_clock;
using Eigen::VectorXd;
using Eigen::MatrixXd;
using Three = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using M =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
struct Expired {};
struct Stored {};
// Preserve the 1e4 guard. An out-of-range L-BFGS line-search trial cancels
// this proposal; it cannot supply coefficients to a caller or stop the run.
struct OversizeTrial {};
struct Quiet {
  console_bridge::LogLevel old = console_bridge::getLogLevel();
  Quiet() {
    console_bridge::setLogLevel(console_bridge::CONSOLE_BRIDGE_LOG_NONE);
  }
  ~Quiet() { console_bridge::setLogLevel(old); }
};

// q0, J evaluate one and the same clamped quintic basis on the original times.
// X is 3 x (n-1), in metres (the third component equals R * yaw correction).
class Window final : public stomp::Task {
public:
  Scene &scene;
  const int n, m, k, ns;
  const double R, target, scale, reg, smooth;
  const int variant;
  const Clock::time_point until;
  const double *t;
  M d[3];
  Three x0[3], p[3];
  const Eigen::Map<const M> J;
  const Eigen::Map<const Three> c0;
  MatrixXd H, W, D, basis, normalizer, last;
  std::mt19937 rand;
  std::normal_distribution<double> gaussian;
  std::uniform_real_distribution<double> flat{-1., 1.};
  int evals = 0, iteration = 0, checks = 0, nvalid = 0, hit = 0;
  double verify_ms = 0., object = 0.;
  Three result;
  std::vector<Curve> controls;
  Window(Scene &s, int mode, int nseg, int samples, const double *durations,
         const double *c, const double *j, double buffer, double stddev,
         double deviation, double bending, unsigned seed, double available)
      : scene(s), n(nseg), m(nseg - 1), k(samples), ns(nseg * samples + 1),
        R(std::max(.05, s.radius)), target(buffer), scale(stddev),
        reg(deviation), smooth(bending), variant(mode),
        until(Clock::now() +
              std::chrono::nanoseconds((long long)(1.e6 * available))),
        t(durations), J(j, n * 6, m), c0(c, n * 6, 3), rand(seed), controls(n) {
    for (int r = 0; r < 3; r++) {
      d[r].resize(ns, m);
      x0[r].resize(ns, 3);
      p[r].resize(ns, 3);
    }
    // Exact derivative of the MINCO evaluation at all interior time samples.
    for (int i = 0; i < ns; i++) {
      int seg = std::min(n - 1, i / k);
      double u = (i - seg * k) * t[seg] / k;
      for (int order = 0; order < 3; order++) {
        Eigen::RowVector<double, 6> a = Eigen::RowVector<double, 6>::Zero();
        double z = 1.;
        for (int l = order; l < 6; l++) {
          a(l) = z * (order ? l : 1) * (order == 2 ? l - 1 : 1);
          z *= u;
        }
        d[order].row(i) = a * J.middleRows(6 * seg, 6);
        x0[order].row(i) = a * c0.middleRows(6 * seg, 6);
      }
    }
    W = d[0].array().square().matrix();
    for (int i = 0; i < ns; i++)
      W.row(i) /= std::max(1e-12, W.row(i).sum());
    D = -2. * MatrixXd::Identity(m, m);
    if (m > 1) {
      D.diagonal(-1).setOnes();
      D.diagonal(1).setOnes();
    }
    H = reg * MatrixXd::Identity(m, m) + smooth * D.transpose() * D;
    if (mode >= 0) {
      stomp::generateSmoothingMatrix(m, 1., basis);
      // A band-limited Gaussian proposal. Antithetic sampling avoids mean
      // drift.
      MatrixXd band =
          (MatrixXd::Identity(m, m) + .3 * D.transpose() * D).inverse();
      for (int i = 0; i < m; i++)
        band.row(i) /= band.row(i).norm();
      normalizer = band;
    }
  }
  void budget() const {
    if (Clock::now() > until)
      throw Expired{};
  }
  // Work only with the actual coefficients. A rollout's sample checks are
  // insufficient. A full independent chain follows after return to Python.
  bool test(const Three &q) {
    auto tic = Clock::now();
    ++checks;
    auto c = (c0 + J * q).eval();
    for (int i = 0; i < n; i++) {
      static constexpr double T[6][6] = {{1},
                                         {1, .2},
                                         {1, .4, .1},
                                         {1, .6, .3, .1},
                                         {1, .8, .6, .4, .2},
                                         {1, 1, 1, 1, 1, 1}};
      for (int j = 0; j < 6; j++) {
        Pose a{};
        double y = 1.;
        for (int l = 0; l <= j; l++) {
          int off = i * 6 + l;
          double z = T[j][l] * y;
          a.p.x += z * c(off, 0);
          a.p.y += z * c(off, 1);
          a.a += z * c(off, 2);
          y *= t[i];
        }
        controls[i][j] = a;
      }
    }
    Hit w;
    double detail[3];
    bool ok =
        verify11(&scene, controls.data(), t, n, 11, &w, detail, nullptr) == 1;
    if (ok) {
      ++nvalid;
      std::vector<int> code(n);
      std::vector<double> info(n * 4);
      ok = limits11(controls.data(), t, n, code.data(), info.data()) == 1;
    }
    if (ok)
      result = c;
    verify_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - tic).count();
    return ok;
  }
  // Shared sampled merit. The linear + quadratic hinge is used by STOMP.
  // L-BFGS uses the differentiable quadratic hinge with the same dynamics.
  double cost(const MatrixXd &x, VectorXd *perKnot, Three *derivative,
              bool check, bool noisy) {
    budget();
    if (!x.allFinite() || x.cwiseAbs().maxCoeff() > 1.e4) {
      if (variant == -1)
        throw OversizeTrial{};
      throw std::domain_error("prior");
    }
    ++evals;
    Three q = x.transpose();
    q.col(2) /= R;
    for (int r = 0; r < 3; r++)
      p[r].noalias() = x0[r] + d[r] * q;
    Three rq = H * x.transpose();
    VectorXd penalty(ns);
    double sum = 0.;
    bool plausible = true;
    Three b[3];
    if (derivative)
      for (auto &h : b)
        h = Three::Zero(ns, 3);
    for (int i = 0; i < ns; i++) {
      const auto y = p[0].row(i);
      Hit h;
      scene.query({{y(0), y(1)}, y(2)}, target, &h, 1);
      if (h.d < .09 - 1.e-12)
        plausible = false;
      double v = std::max(0., target - h.d);
      double val = v * v + (perKnot ? .12 * v : 0.);
      if (derivative && v > 0.)
        b[0].row(i) << -2 * v * h.n.x, -2 * v * h.n.y, -2 * v * h.yaw;
      for (int order = 1; order <= 2; order++) {
        auto cart = p[order].row(i).head<2>();
        double a = cart.norm(), spin = p[order](i, 2);
        double linear = order == 1 ? 1.25 : 1.55,
               angular = order == 1 ? 2.1 : 4.5;
        if (a > linear + 1e-8 || std::abs(spin) > angular + 1e-8)
          plausible = false;
        double u = std::max(0., a - .98 * linear);
        double w = std::max(0., std::abs(spin) - .98 * angular);
        val += .25 * (u * u + R * R * w * w);
        if (derivative) {
          if (u > 0.)
            b[order].row(i).head<2>() = (.5 * u / a) * cart;
          b[order](i, 2) = R * R * std::copysign(.5 * w, spin);
        }
      }
      penalty(i) = val / k;
      sum += penalty(i);
    }
    if (derivative) {
      for (int r = 0; r < 3; r++) {
        b[r].col(2) /= R;
        rq.noalias() += d[r].transpose() * b[r] / k;
      }
      *derivative = rq;
    }
    const double norm =
        .5 * (x.transpose().array() * (H * x.transpose()).array()).sum();
    if (perKnot) {
      *perKnot = W.transpose() * penalty;
      perKnot->array() +=
          .5 * reg * x.colwise().squaredNorm().transpose().array() +
          .5 * smooth * (D * x.transpose()).rowwise().squaredNorm().array();
    }
    object = sum + norm;
    if (check && plausible && test(q)) {
      hit = noisy ? 2 : 1;
      if (noisy || derivative)
        throw Stored{};
    }
    return object;
  }
  bool generateNoisyParameters(const MatrixXd &x, std::size_t, std::size_t,
                               int it, int roll, MatrixXd &xp,
                               MatrixXd &noise) override {
    budget();
    iteration = it;
    if (variant == 0) {
      for (int j = 0; j < m; j++)
        for (int a = 0; a < 3; a++)
          noise(a, j) = scale * flat(rand);
    } else {
      if (roll % 2 == 0) {
        MatrixXd z(3, m);
        for (int j = 0; j < m; j++)
          for (int a = 0; a < 3; a++)
            z(a, j) = gaussian(rand);
        last = (scale / std::sqrt(1. + .18 * (it - 1))) * z * normalizer;
      }
      noise = (roll % 2 == 0) ? last : -last;
    }
    xp = x + noise;
    return true;
  }
  bool computeNoisyCosts(const MatrixXd &x, std::size_t, std::size_t, int, int,
                         VectorXd &v, bool &ok) override {
    cost(x, &v, nullptr, variant == 2, true);
    ok = false;
    return true;
  }
  bool computeCosts(const MatrixXd &x, std::size_t, std::size_t, int,
                    VectorXd &v, bool &ok) override {
    cost(x, &v, nullptr, true, false);
    ok = hit != 0;
    return true;
  }
  bool filterParameterUpdates(std::size_t, std::size_t, int, const MatrixXd &,
                              MatrixXd &u) override {
    MatrixXd candidate = u * basis.transpose();
    if (variant == 0)
      u = candidate;
    else
      u = .75 * u + .25 * candidate;
    return true;
  }
  static double objective(void *user, const VectorXd &x, VectorXd &grad,
                          double &old) {
    Window &obj = *static_cast<Window *>(user);
    Three g;
    old = obj.cost(Eigen::Map<const MatrixXd>(x.data(), 3, obj.m), nullptr, &g,
                   true, false);
    grad = Eigen::Map<const VectorXd>(g.data(), x.size());
    return old;
  }
  static int progress(void *user, const VectorXd &, const VectorXd &, double,
                      double, int k, int) {
    auto &self = *static_cast<Window *>(user);
    self.iteration = k;
    self.budget();
    return 0;
  }
};
} // namespace compare11

// The Python side verifies every dimension before dispatch and cancels overrun.
extern "C" __attribute__((visibility("default"))) int
optref11(Scene *s, int mode, int n, int k, const double *t, const double *c,
         const double *J, double buffer, double sigma, double reg, double bend,
         unsigned seed, double cap, int maxiter, int rollouts, double heat,
         double *sol, double *stats, const double *probe) {
  using namespace compare11;
  if (n < 2 || n > 256 || k < 1 || k > 64 || !s || !c || !J || !sol || !stats ||
      !t || maxiter < 1 || rollouts < 2 || heat < 0 || !(cap > 0) ||
      !(cap <= 1e6))
    return -2;
  try {
    auto task = std::make_shared<Window>(*s, mode, n, k, t, c, J, buffer, sigma,
                                         reg, bend, seed, cap);
    int status = 0;
    try {
      if (mode == -2) {
        if (!probe)
          return -2;
        Three g;
        stats[0] = task->cost(Eigen::Map<const MatrixXd>(probe, 3, n - 1),
                              nullptr, &g, false, false);
        std::copy_n(g.data(), 3 * (n - 1), sol);
        return 1;
      }
      if (mode == -1) {
        VectorXd vector = VectorXd::Zero(3 * (n - 1));
        double value = 0.;
        lbfgs::lbfgs_parameter_t controls;
        lbfgs::lbfgs_load_default_parameters(controls);
        controls.max_iterations = maxiter;
        controls.g_epsilon = 1.e-9;
        status =
            lbfgs::lbfgs_optimize(vector, value, &Window::objective, nullptr,
                                  &Window::progress, task.get(), controls);
      } else {
        Quiet muted;
        stomp::StompConfiguration config{};
        config.num_timesteps = n - 1;
        config.num_dimensions = 3;
        config.delta_t = 1.;
        config.initialization_method =
            stomp::TrajectoryInitializations::LINEAR_INTERPOLATION;
        config.num_iterations = maxiter;
        config.num_iterations_after_valid = 0;
        config.num_rollouts = rollouts;
        config.max_rollouts = rollouts + 1;
        config.control_cost_weight = 0.;
        config.exponentiated_cost_sensitivity = heat;
        stomp::Stomp alg(config, task);
        MatrixXd initial = MatrixXd::Zero(3, n - 1), answer;
        status = alg.solve(initial, answer) ? 1 : 0;
      }
    } catch (Expired const &) {
      status = -10;
    } catch (Stored const &) {
      status = 2;
    } catch (OversizeTrial const &) {
      if (mode != -1 || task->hit)
        return -3;
      status = -1111;
    }
    stats[0] = task->object;
    stats[1] = task->evals;
    stats[2] = task->iteration;
    stats[3] = task->checks;
    stats[4] = task->verify_ms;
    stats[5] = task->nvalid;
    stats[6] = status;
    stats[7] = task->hit;
    if (task->hit)
      std::copy_n(task->result.data(), 18 * n, sol);
    return task->hit;
  } catch (std::exception const &) {
    return -3;
  }
}
