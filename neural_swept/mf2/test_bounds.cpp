#include "bounds.h"
#include <cassert>
#include <iostream>
#include <random>
using namespace mf2;
int main() {
  C c = C::Zero();
  c(1, 0) = 10;
  c(0, 0) = -5;
  Ball b{V::Zero(), .1};
  assert(b.lower(Segment(c, 1), V::Zero(), 0, 1, 4, 0, .01) <= -.1);
  c.setZero();
  c(0, 2) = M_PI - .5;
  c(1, 2) = 1;
  b.center = V(1, 0);
  assert(b.lower(Segment(c, 1), V(-1, 0), 0, 1, 3, 0, .01) <= -.1);
  auto p = Segment(c, 1);
  p.v.x() = NAN;
  assert(std::isinf(b.lower(p, V::Zero(), 0, 1, 3, 0, .01)));
  std::mt19937 g(471);
  std::uniform_real_distribution<double> u(-1, 1);
  for (int j = 0; j < 2000; j++) {
    for (int i = 0; i < 18; i++)
      c.data()[i] = u(g);
    Segment s(c, 1.1 + .9 * u(g));
    V x(u(g), u(g));
    b.center = V(u(g), u(g));
    double lb = b.lower(s, x, 0, s.T, 4, .1, .01);
    for (int k = 0; k <= 256; k++) {
      Q pose = s.at(s.T * k / 256);
      assert(lb <= (body(pose, x) - b.center).norm() - b.r + 1e-10);
    }
  }
  std::cout << "2000 quintics / 514000 bound comparisons passed\n";
}
