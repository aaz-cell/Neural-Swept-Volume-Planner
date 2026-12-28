// Row-major double buffers; layout and input validation in engine.py.
#include "loss.h"
#include <isweep_planner/optimization/svsdf_backend/utils/minco.hpp>
#include <isweep_planner/swept_distance/shared.h>
namespace mf2 {
using namespace isweep_planner;
using M = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using Vec = Eigen::VectorXd;
struct Shape {
  Polygon bodyPoly;
  std::array<std::vector<Polygon>, 8> cells;
  std::array<Ball, 8> balls;
  Eight weight;
  double radius = 0;
  SharedMLP net;
  bool loaded;
  Shape(const double *data, const char *file) {
    auto read = [&]() {
      int n = *data++;
      Polygon p;
      for (int i = 0; i < n; i++) {
        p.emplace_back(data[0], data[1]);
        data += 2;
      }
      return p;
    };
    bodyPoly = read();
    for (auto v : bodyPoly)
      radius = std::max(radius, v.norm());
    for (int i = 0; i < 8; i++) {
      balls[i] = {V(data[0], data[1]), data[2]};
      weight[i] = data[3];
      int n = data[4];
      data += 5;
      while (n-- > 0)
        cells[i].push_back(read());
    }
    loaded = net.load(file, bodyPoly) && net.top2();
  }
};
extern "C" Shape *makeShape(double *data, const char *file) {
  return new Shape(data, file);
}
extern "C" void releaseShape(Shape *s) { delete s; }
enum Field {
  Selected,
  Lower,
  Raw,
  Cal,
  Time,
  GX,
  GY,
  Valid,
  Fallback,
  Spread,
  Distance,
  Critical,
  X,
  Y,
  Winner,
  Factor,
  Duplicate,
  Ambiguous,
  Best,
  Err,
  Fields
};
enum Meter {
  Bound,
  Routing,
  Forward,
  Rows,
  Batches,
  ExactMS,
  ExactCount,
  FallbackMS,
  FallbackCount,
  Backward,
  Cancel,
  Groups,
  Bias,
  SoftBound,
  DuplicateCount,
  Jerk,
  Dynamic,
  Obs,
  MincoMS,
  Opposing,
  Active,
  MaxV,
  MaxA,
  MaxW,
  MaxAlpha
};
struct Contact {
  double d = INFINITY, t = 0;
  V g = V::Zero();
  bool tied = false;
};
Contact query(const Shape &shape, int k, const Segment &p, V o, double l,
              double h, int steps) {
  auto sdf = [&](double t) {
    V a = body(p.at(t), o);
    if (k == 8)
      return queryPolygonSignedDistance(shape.bodyPoly, a);
    PolygonSdfQuery best;
    best.signed_distance = INFINITY;
    for (auto &poly : shape.cells[k]) {
      auto v = queryPolygonSignedDistance(poly, a);
      if (v.signed_distance < best.signed_distance)
        best = v;
    }
    return best;
  };
  auto r = search(Window{Q::Zero(), Q::Zero(), l, h}, steps, 32,
                  [&](double t) { return sdf(t).signed_distance; });
  bool tie = false;
  for (double t : r.minima)
    if (std::abs(t - r.u) > 1e-4 &&
        std::abs(sdf(t).signed_distance - r.d) < 1e-7)
      tie = true;
  Q q = p.at(r.u);
  V g = R(q.z()) * sdf(r.u).gradient;
  // A penetration minimum can sit at a medial-axis kink. Interpolate limiting
  // normals so that the temporal subgradient is zero (interior times only).
  double eps = (h - l) * 1e-5;
  if (r.d < 0 && r.u > l + eps && r.u < h - eps) {
    V left = R(q.z()) * sdf(r.u - eps).gradient,
      right = R(q.z()) * sdf(r.u + eps).gradient;
    if ((left - right).norm() > .01) {
      tie = true;
      Q velocity = p.at(r.u, 1);
      double a = poseGrad(q, o, left).dot(velocity),
             b = poseGrad(q, o, right).dot(velocity);
      if (a < 0 && b > 0)
        g = (b * left - a * right) / (b - a);
    }
  }
  return {r.d, r.u, g, tie};
}
struct Job {
  int piece, idx;
  V o;
  double l, h;
  int start = 0, count = 0;
  std::array<int, 8> ids{};
  double *row;
};
struct Context {
  std::vector<Segment> ps;
  std::vector<Feature> batch;
  std::vector<Estimate> predictions;
  std::vector<Job> jobs;
};
static thread_local Context ctx;
extern "C" double evaluate(Shape *s, int n, double *q, double *dt, int no,
                           double *obs, double *opts, double *out,
                           double *meters, double *coeff, double *gradient,
                           double *times) {
  auto clock = Clock::now();
  const int mode = opts[0], agg = opts[1], source = opts[2], sub = opts[3],
            depth = opts[4], steps = opts[5];
  // source 0 global oracle, 1 neural Hard-Min, 2 local geometry, 3 audit, 4
  // verify
  bool audit = source == 3, verify = source == 4,
       neural = (source == 1 || audit) && s->loaded;
  bool local = source == 2 || (source == 1 && !neural);
  double safe = opts[6], threshold = safe + opts[7], beta = opts[8],
         jerk = opts[9], dynamic = opts[10], lambda = opts[11], tol = opts[12];
  int nj = n * sub * no;
  auto &ps = ctx.ps;
  auto &jobs = ctx.jobs;
  auto &batch = ctx.batch;
  auto &pred = ctx.predictions;
  ps.clear();
  jobs.clear();
  batch.clear();
  pred.clear();
  jobs.reserve(nj);
  if (neural)
    batch.reserve(nj * 8);
  minco::MINCO_S3NU solver;
  Eigen::Map<M> nodes(q, n + 1, 3);
  Eigen::Map<Vec> duration(dt, n);
  Eigen::Matrix3d a = Eigen::Matrix3d::Zero(), b = a;
  a.col(0) = nodes.row(0).transpose();
  b.col(0) = nodes.row(n).transpose();
  solver.setConditions(a, b, n);
  solver.setParameters(nodes.middleRows(1, n - 1).transpose(), duration);
  Eigen::Map<M> cf(coeff, 6 * n, 3);
  cf = solver.getCoeffs();
  Eigen::MatrixX3d dc = Eigen::MatrixX3d::Zero(6 * n, 3);
  Vec dT = Vec::Zero(n);
  double energy;
  solver.getEnergy(energy);
  meters[Jerk] = energy;
  if (jerk) {
    solver.getEnergyPartialGradByCoeffs(dc);
    dc *= jerk;
    solver.getEnergyPartialGradByTimes(dT);
    dT *= jerk;
  }
  for (int i = 0; i < n; i++) {
    ps.emplace_back(cf.middleRows<6>(6 * i), dt[i]);
    auto &p = ps.back();
    for (int j = 0; j <= 6; j++)
      for (int order : {1, 2}) {
        double t = dt[i] * j / 6;
        Q x = p.at(t, order), g = Q::Zero();
        double r = xy(x).norm(), v = order == 1 ? 1.25 : 1.55,
               w = order == 1 ? 2.1 : 4.5;
        if (r > v)
          g.head<2>() = (1 - v / r) * xy(x);
        if (std::abs(x.z()) > w)
          g.z() = x.z() - std::copysign(w, x.z());
        meters[Dynamic] += dynamic * g.squaredNorm() / 7;
        dc.middleRows<6>(6 * i) +=
            (2 * dynamic / 7) * basis(t, order) * g.transpose();
        Q dx = order == 1 ? p.at(t, 2)
                          : Q(6 * p.c.row(3).transpose() +
                              24 * t * p.c.row(4).transpose() +
                              60 * t * t * p.c.row(5).transpose());
        dT[i] += 2 * dynamic / 7 * (j / 6.) * g.dot(dx);
      }
  }
  meters[MincoMS] += ms(clock);
  clock = Clock::now();
  for (int i = 0; i < n; i++)
    for (int j = 0; j < sub; j++) {
      auto &p = ps[i];
      double l = dt[i] * j / sub, h = dt[i] * (j + 1) / sub;
      std::array<Q, 5> poses;
      for (int u = 0; u < 5; u++)
        poses[u] = p.at(l + (h - l) * u / 4);
      for (int o = 0; o < no; o++) {
        int id = (i * sub + j) * no + o;
        Job job{i, o, V(obs[2 * o], obs[2 * o + 1]), l, h};
        job.row = out + id * 9 * Fields;
        job.start = batch.size();
        if (source != 0 && !verify) {
          Feature f;
          f.encode(s->bodyPoly, job.o, poses, descriptor(s->bodyPoly), true);
          std::array<std::pair<double, int>, 8> rank;
          auto tic = Clock::now();
          if (mode == 0 || audit) {
            for (int k = 0; k < 8; k++)
              job.row[k * Fields + Lower] =
                  s->balls[k].lower(p, job.o, l, h, depth, threshold, tol);
            meters[Bound] += ms(tic);
          }
          for (int k = 0; k < 8; k++) {
            double d = INFINITY;
            if (mode != 0 && mode != 8)
              for (auto &x : f.local)
                d = std::min(d, (x - s->balls[k].center).squaredNorm());
            rank[k] = {d, k};
          }
          if (mode != 0 && mode != 8)
            std::sort(rank.begin(), rank.end());
          bool keep = true;
          if (source == 1 && mode == 2 && neural) {
            int second = -1;
            int first = s->net.route(
                f, threshold + p.speed(s->radius) * (h - l) / 8 + 1e-5,
                &second);
            keep = first >= 0;
            if (keep) {
              rank[0].second = first;
              rank[1].second = second;
            }
          }
          for (int z = 0; keep && z < (mode ? mode : 8); z++) {
            int k = rank[z].second;
            double *r = job.row + k * Fields;
            if (!mode && r[Lower] > threshold)
              continue;
            r[Selected] = 1;
            job.ids[job.count++] = k;
            if (neural) {
              f.region = k;
              batch.push_back(f);
            }
          }
        }
        jobs.push_back(job);
      }
    }
  meters[Routing] += ms(clock) - meters[Bound];
  if (batch.size()) {
    clock = Clock::now();
    pred = s->net.branches(batch);
    meters[Rows] = batch.size();
    meters[Batches] = 1;
    meters[Forward] = ms(clock);
  }
  // Compare contacts on shared Voronoi vertices and common time endpoints only.
  using Witness = std::pair<double, V>;
  std::vector<std::vector<Witness>> previous(no);
  double offset = 0;
  for (auto &j : jobs) {
    const auto &p = ps[j.piece];
    int i = j.piece;
    auto r = j.row;
    auto summary = r + 8 * Fields;
    if (j.idx == 0 && j.l == 0 && i > 0)
      offset += dt[i - 1];
    Eight d, weight;
    d.fill(INFINITY);
    weight.fill(1.);
    std::array<Contact, 8> hits;
    int win = -1;
    bool fallback = false;
    if (neural && j.count) {
      double lo = INFINITY, hi = -INFINITY;
      for (int z = 0; z < j.count; z++) {
        auto &e = pred[j.start + z];
        if (e.d < lo || win < 0) {
          lo = e.d;
          win = z;
        }
        hi = std::max(hi, e.d);
      }
      double spread = hi - lo;
      double lb = (body(p.at(.5 * (j.l + j.h)), j.o)).norm() - s->radius -
                  p.v.x() * (j.h - j.l) * .5 - 1e-8;
      fallback = spread > .03;
      for (int z = 0; z < j.count; z++) {
        int k = j.ids[z];
        double *v = r + k * Fields;
        auto &e = pred[j.start + z];
        V g = V::Zero();
        for (int m = 0; m < 5; m++)
          g += R(batch[j.start + z].pose[m].z()) *
               e.gradient.segment<2>(3 * m).cast<double>();
        double margin = .004;
        if (s->net.shapeIndex == 2)
          margin = std::max(margin, opts[14 +
                                         2 * (std::abs(e.d) < .03   ? 0
                                              : std::abs(e.d) < .15 ? 1
                                                                    : 2) +
                                         (spread > .005)]);
        v[Raw] = e.d;
        v[Cal] = e.d - margin;
        v[Time] = j.l + (j.h - j.l) * e.timeFraction;
        v[GX] = g.x();
        v[GY] = g.y();
        v[Spread] = spread;
        v[Valid] = e.valid && g.allFinite() && g.norm() > .05 && g.norm() < 3 &&
                   e.d >= lb;
        fallback |= !v[Valid];
        if (z == win) {
          v[Best] = 1;
          for (double h : {0., safe})
            fallback |= e.d >= h && v[Cal] <= h;
        }
      }
      for (int z = 0; z < j.count; z++)
        r[j.ids[z] * Fields + Fallback] = fallback;
      summary[Fallback] = fallback;
      if (fallback)
        meters[FallbackCount]++;
    }
    auto tic = Clock::now();
    if (verify || source == 0 || audit || fallback) {
      Contact a = query(*s, 8, p, j.o, j.l, j.h, steps);
      summary[Distance] = a.d;
      summary[Critical] = a.t;
      summary[X] = a.g.x();
      summary[Y] = a.g.y();
      summary[Ambiguous] = a.tied;
      summary[Err] = p.speed(s->radius) * (j.h - j.l) / (2 * steps);
      if (!audit && !verify) {
        d[0] = a.d;
        hits[0] = a;
      }
      if (fallback && !audit)
        meters[FallbackMS] += ms(tic);
      else
        meters[ExactMS] += ms(tic);
      meters[ExactCount]++;
    }
    if (verify)
      continue;
    tic = Clock::now();
    if (local || audit) {
      for (int k = 0; k < 8; k++) {
        auto v = r + k * Fields;
        if (!audit && !v[Selected])
          continue;
        auto a = hits[k] = query(*s, k, p, j.o, j.l, j.h, steps);
        meters[ExactCount]++;
        v[Distance] = a.d;
        v[Critical] = a.t;
        v[X] = a.g.x();
        v[Y] = a.g.y();
        v[Ambiguous] = a.tied;
        if (v[Selected])
          d[k] = a.d;
        if (opts[13])
          weight[k] = s->weight[k];
      }
      meters[ExactMS] += ms(tic);
    }
    tic = Clock::now();
    auto add = [&](double t, V g, double factor) {
      Q pg = poseGrad(p.at(t), j.o, g) * factor;
      dc.middleRows<6>(6 * i) += basis(t) * pg.transpose();
      dT[i] += (t / p.T) * pg.dot(p.at(t, 1));
      return pg;
    };
    if (source == 1 && neural && !fallback && win >= 0) {
      int k = j.ids[win];
      double h = std::max(0., safe - r[k * Fields + Cal]);
      meters[Obs] += lambda * h * h;
      auto &e = pred[j.start + win];
      for (int u = 0; u < 5; u++) {
        double t = j.l + (j.h - j.l) * u / 4;
        add(t, R(p.at(t).z()) * e.gradient.segment<2>(3 * u).cast<double>(),
            -2 * lambda * h);
      }
    } else {
      // Deterministic ownership of coincident active witnesses; never normalize
      // by routed K.
      auto &prev = previous[j.idx];
      std::vector<Witness> next;
      if (agg == 2)
        for (int k = 0; k < 8; k++)
          if (d[k] < safe) {
            auto &a = hits[k];
            Witness w{offset + a.t, j.o - a.d * a.g};
            bool dup = false;
            for (auto &old : prev)
              if (std::abs(old.first - w.first) < 1e-7 &&
                  (old.second - w.second).norm() < 1e-7)
                dup = true;
            if (dup) {
              r[k * Fields + Duplicate] = 1;
              meters[DuplicateCount]++;
              d[k] = INFINITY;
            } else
              prev.push_back(w);
            if (std::abs(j.h - a.t) < 1e-7)
              next.push_back(w);
          }
      prev.swap(next);
      Loss loss(d, weight, safe, agg, beta);
      if (loss.winner >= 0) {
        r[loss.winner * Fields + Winner] = 1;
        meters[Obs] += lambda * loss.cost;
        if (agg == 1) {
          meters[Bias] += loss.bias;
          meters[SoftBound] += std::log(std::max(1, j.count)) / beta;
        }
        Q sum = Q::Zero();
        double scale = 0;
        int count = 0;
        for (int k = 0; k < 8; k++)
          if (loss.derivative[k]) {
            double f = lambda * loss.derivative[k];
            r[k * Fields + Factor] = f;
            Q g = add(hits[k].t, hits[k].g, f);
            sum += g;
            scale += g.norm();
            count++;
          }
        meters[Active] += count;
        if (count > 1 && scale > 1e-12) {
          meters[Groups]++;
          meters[Cancel] += 1 - sum.norm() / scale;
        }
      }
    }
    meters[Backward] += ms(tic);
  }
  clock = Clock::now();
  Eigen::Matrix3Xd dq;
  Vec dtime;
  solver.propogateGrad(dc, dT, dq, dtime);
  Eigen::Map<M>(gradient, n - 1, 3) = dq.transpose();
  Eigen::Map<Vec>(times, n) = dtime;
  meters[Backward] += ms(clock);
  return meters[Obs] + meters[Dynamic] + jerk * energy;
}
} // namespace mf2
