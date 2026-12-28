#include "loss.h"
#include <cassert>
#include <iostream>
using namespace mf2;
int main() {
  Eight d, w;
  d.fill(INFINITY);
  w.fill(.125);
  for (int mode : {0, 1, 2}) {
    d.fill(INFINITY);
    assert(Loss(d, w, .09, mode, 100).cost == 0);
    for (int n = 1; n <= 8; n++) {
      d[n - 1] = -.001 * n;
      for (double beta : {50., 100., 200.}) {
        Loss a(d, w, .09, mode, beta);
        assert(a.bias >= 0 && a.bias <= log(n) / beta + 1e-12);
        for (int i = 0; i < n; i++) {
          auto p = d, m = d;
          p[i] += 1e-7;
          m[i] -= 1e-7;
          assert(std::abs((Loss(p, w, .09, mode, beta).cost -
                           Loss(m, w, .09, mode, beta).cost) /
                              2e-7 -
                          a.derivative[i]) < 1e-8);
        }
      }
    }
  }
  std::cout << "hard, soft, multi derivatives passed\n";
}
