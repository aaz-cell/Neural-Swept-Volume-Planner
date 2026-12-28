#pragma once
#include "world.h"
#include <queue>
namespace four {
struct Small {
  float a[24][10], b[24], c[12][24], d[12], cal[2];
  bool load(const char *path) {
    std::ifstream f(path);
    for (auto &v : a)
      for (auto &x : v)
        f >> x;
    for (auto &x : b)
      f >> x;
    for (auto &v : c)
      for (auto &x : v)
        f >> x;
    for (auto &x : d)
      f >> x;
    return bool(f >> cal[0] >> cal[1]);
  }
  void eval(const double *s, int k, double *y) const {
    float h[24], z[10];
    for (int i = 0; i < 9; i++)
      z[i] = 12 * (s[i] - s[k]);
    z[9] = k * .125;
    for (int i = 0; i < 24; i++) {
      float v = b[i];
      for (int j = 0; j < 10; j++)
        v += a[i][j] * z[j];
      h[i] = v / (1 + std::exp(-v));
    }
    for (int i = 0; i < 12; i++) {
      float v = d[i];
      for (int j = 0; j < 24; j++)
        v += c[i][j] * h[j];
      y[i] = v;
    }
  }
};
inline double quad(double *s, int k) {
  if (!k || k == 8)
    return k / 8.;
  double h = s[k - 1] + s[k + 1] - 2 * s[k];
  return (k + std::clamp(.5 * (s[k - 1] - s[k + 1]) / std::max(h, 1.e-7), -.5,
                         .5)) /
         8;
}
struct Minimum {
  Map4 &m;
  const Segment &p;
  V o;
  double l, h;
  double d = INFINITY, u = 0, initial = 0, raw = INFINITY, sd = 0, st = 0,
         gap = INFINITY;
  int calls = 0, steps = 0, back = 0;
  double feature = 0, net = 0;
  double value(double t) {
    ++calls;
    double a = queryPolygonSignedDistance(m.geo->s->bodyPoly,
                                          body(p.at(l + (h - l) * t), o))
                   .signed_distance;
    if (a < d) {
      u = t;
      d = a;
    }
    return a;
  }
  // Bounded Brent iteration. Parabolic proposals must remain inside the
  // bracket.
  void brent(double a, double b, double x, double fx, int limit = 18) {
    double w = x, v = x, fw = fx, fv = fx, e = 0, z = 0;
    for (int i = 0; i < limit; i++) {
      double mid = (a + b) * .5, tol = 1e-6;
      if (std::abs(x - mid) <= 2 * tol - (b - a) * .5)
        break;
      ++steps;
      bool par = false;
      if (std::abs(e) > tol) {
        double r = (x - w) * (fx - fv), q = (x - v) * (fx - fw),
               t = (x - v) * q - (x - w) * r;
        q = 2 * (q - r);
        if (q > 0)
          t = -t;
        else
          q = -q;
        double old = e;
        e = z;
        if (std::abs(t) < std::abs(.5 * q * old) && t > q * (a - x) &&
            t < q * (b - x)) {
          z = t / q;
          par = true;
          if (x + z - a < 2 * tol || b - x - z < 2 * tol)
            z = std::copysign(tol, mid - x);
        }
      }
      if (!par) {
        e = (x >= mid ? a : b) - x;
        z = .38196601125 * e;
      }
      double y = std::clamp(x + std::copysign(std::max(tol, std::abs(z)), z), a,
                            b),
             fy = value(y);
      if (fy <= fx) {
        if (y >= x)
          a = x;
        else
          b = x;
        v = w;
        fv = fw;
        w = x;
        fw = fx;
        x = y;
        fx = fy;
      } else {
        if (y < x)
          a = y;
        else
          b = y;
        if (fy <= fw || w == x) {
          v = w;
          fv = fw;
          w = y;
          fw = fy;
        } else if (fy <= fv || v == x || v == w) {
          v = y;
          fv = fy;
        }
      }
    }
  }
  void newton(double a, double b, double x, double fx) {
    for (int i = 0; i < 5; i++) {
      double w = std::min({.0002, x - a, b - x});
      if (w < 1e-7)
        break;
      steps++;
      double L = value(x - w), R = value(x + w), den = L + R - 2 * fx;
      if (den < 1e-12)
        break;
      double y = x + .5 * w * (L - R) / den;
      if (!(y > a && y < b))
        break;
      if (std::abs(y - x) < 1e-6)
        return;
      double fy = value(y);
      if (fy > fx)
        break;
      x = y;
      fx = fy;
    }
    back = 1;
    brent(a, b, x, fx);
  }
  // Bound only this minimum. Never discard a different obstacle/event using d.
  void bound(double eps) {
    struct Node {
      double a, b, lo;
      bool operator<(const Node &z) const { return lo > z.lo; }
    };
    std::priority_queue<Node> q;
    double speed = p.speed(m.geo->s->radius) * (h - l);
    auto add = [&](double a, double b) {
      double y = value(.5 * (a + b));
      q.push({a, b, y - speed * (b - a) * .5 - 1e-10});
    };
    add(0, 1);
    while (d - q.top().lo > eps && steps < 4096) {
      auto t = q.top();
      q.pop();
      double mid = .5 * (t.a + t.b);
      steps++;
      add(t.a, mid);
      add(mid, t.b);
    }
    gap = std::max(0., d - q.top().lo);
  }
  void run(int method, const Small &model, Model *old = nullptr) {
    double s[9];
    bool ok = true;
    if (method == 0) {
      double prev = INFINITY, last = INFINITY;
      for (int i = 0; i <= 768; i++) {
        double y = value(i / 768.);
        if (i >= 2 && prev >= last && last < y)
          brent((i - 2) / 768., i / 768., (i - 1) / 768., last, 32);
        prev = last;
        last = y;
      }
      gap = p.speed(m.geo->s->radius) * (h - l) / 1536;
      return;
    }
    if (method == 5) {
      value(0);
      value(1);
      bound(.0005);
      return;
    }
    if (method <= 4) {
      for (int i = 0; i <= 8; i++)
        s[i] = value(i / 8.);
      initial = u;
      raw = d;
      if (method == 2)
        value(quad(s, int(u * 8)));
      if (method >= 3)
        for (int i = 1; i < 8; i++)
          if (s[i] <= s[i - 1] && s[i] < s[i + 1]) {
            if (method == 3)
              brent((i - 1) / 8., (i + 1) / 8., i / 8., s[i]);
            else
              newton((i - 1) / 8., (i + 1) / 8., i / 8., s[i]);
          }
      return;
    }
    auto tick = Clock::now();
    V g;
    if (method == 6) {
      old->x.resize(9, 8);
      Row rows[8];
      for (int k = 0; k < 8; k++) {
        for (int i = 0; i < 9; i++) {
          double a =
              m.geo->ras[k].at(body(p.at(l + (h - l) * i / 8), o), g, ok);
          rows[k].samples[i] = a;
          if (a < rows[k].base) {
            rows[k].base = a;
            rows[k].index = i;
          }
        }
        rows[k].feed(*old, k);
      }
      feature = ms(tick);
      tick = Clock::now();
      old->forward();
      for (int k = 0; k < 8; k++) {
        double y = rows[k].base + .01 * old->out(0, k);
        if (y < raw) {
          raw = y;
          initial =
              std::clamp((rows[k].index + double(old->out(1, k))) / 8, 0., 1.);
        }
      }
      net = ms(tick);
      if (ok) {
        value(initial);
        return;
      }
    } else {
      for (int i = 0; i < 9; i++)
        s[i] = m.at(body(p.at(l + (h - l) * i / 8), o), g, ok);
      feature = ms(tick);
    }
    if (!ok) {
      back = 1;
      run(method == 9 || method == 11 ? 5 : 3, model);
      return;
    }
    int k = std::min_element(s, s + 9) - s;
    initial = quad(s, k);
    raw = s[k];
    double z[12] = {};
    if (method != 10 && method != 11 && (method != 12 || (k > 0 && k < 8))) {
      tick = Clock::now();
      model.eval(s, k, z);
      raw += .01 * z[0];
      sd = model.cal[0] * std::max(.0001, .005 * std::log1p(std::exp(z[1])));
      st = model.cal[1] * std::max(.001, .05 * std::log1p(std::exp(z[2])));
      initial =
          std::clamp((method == 12 ? initial : k / 8.) + z[3] / 8., 0., 1.);
      net = ms(tick);
    }
    if (method == 7) {
      value(initial);
      return;
    }
    if (method == 9 || method == 11) {
      value(0);
      value(1);
      if (method == 9) {
        int rank[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
        std::partial_sort(rank, rank + 3, rank + 9,
                          [&](int a, int b) { return s[a] < s[b]; });
        for (int i = 0; i < 3; i++)
          value(std::clamp((rank[i] + z[3 + i]) / 8., 0., 1.));
      } else
        value(initial);
      bound(.0005);
      return;
    }
    // Independent brackets for all sampled valleys + endpoint checks.
    value(0);
    value(1);
    double y = value(initial);
    if (k > 0 && k < 8)
      brent(std::min(initial, (k - 1) / 8.), std::max(initial, (k + 1) / 8.),
            initial, y);
    else if (initial > 0 && initial < 1)
      brent(std::max(0., initial - .125), std::min(1., initial + .125), initial,
            y);
    for (int i = 1; i < 8; i++)
      if (i != k && s[i] <= s[i - 1] && s[i] < s[i + 1])
        brent((i - 1) / 8., (i + 1) / 8., i / 8., value(i / 8.));
  }
};
} // namespace four
