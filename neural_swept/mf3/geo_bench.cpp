#include "../mf2/bounds.h"
#include <iostream>
#include <random>
using namespace mf2;
using namespace isweep_planner;
volatile double sink = 0;
int main() {
  std::vector<std::array<int, 3>> tests;
  for (int b : {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024})
    for (int n = 4; n <= 1024; n *= 2)
      for (int k : {4, 8, 16, 32})
        tests.push_back({b, n, k});
  std::mt19937 gen(817);
  std::shuffle(tests.begin(), tests.end(), gen);
  std::cout << "batch,vertices,regions,repeat,full_sdf,cell_sdf,full_search,"
               "cell_search,coarse,lower,copy_alloc\n";
  for (auto test : tests) {
    auto [b, n, k] = test;
    Polygon full, part;
    for (int i = 0; i < n; i++)
      full.push_back(.5 * V(cos(i * 2 * M_PI / n), sin(i * 2 * M_PI / n)));
    // Exact angular sector, intersect radial rays with polygon edges when k>n.
    part.push_back(V::Zero());
    part.push_back(full[0]);
    for (int i = 1; i * k < n; i++)
      part.push_back(full[i]);
    double a = 2 * M_PI / k;
    part.push_back(k <= n ? full[n / k]
                          : .5 * cos(M_PI / n) / cos(a - M_PI / n) *
                                V(cos(a), sin(a)));
    Ball ball{V(.2, .1), 0};
    for (auto v : part)
      ball.r = std::max(ball.r, (v - ball.center).norm());
    C c = C::Zero();
    c.row(1) << .25, .08, .6;
    Segment seg(c, 1);
    Polygon obs;
    for (int i = 0; i < b; i++)
      obs.emplace_back(.43 + .25 * sin(i * 1.7), .19 * cos(i * .7));
    for (int rep = -1; rep < 9; ++rep) {
      std::array<double, 7> time{};
      std::array<int, 7> order{0, 1, 2, 3, 4, 5, 6};
      std::shuffle(order.begin(), order.end(), gen);
      for (auto j : order) {
        auto t = Clock::now();
        double sum = 0;
        if (j == 6) {
          auto v = obs;
          sum += v.back().x();
        } else
          for (auto o : obs) {
            if (j < 2)
              sum += queryPolygonSignedDistance(j ? part : full, o)
                         .signed_distance;
            else if (j <= 3)
              sum +=
                  search(Window{Q::Zero(), Q::Zero(), 0, 1}, 24, 32,
                         [&](double u) {
                           return queryPolygonSignedDistance(
                                      j == 2 ? full : part, body(seg.at(u), o))
                               .signed_distance;
                         })
                      .d;
            else if (j == 4) {
              V x = body(seg.at(.5), o);
              sum += std::max(x.norm() - .5,
                              (x.cwiseAbs().array() - .5).maxCoeff());
            } else
              sum += ball.lower(seg, o, 0, 1, 3, .108, .012);
          }
        sink += sum;
        time[j] = ms(t) * 1000;
      }
      if (rep >= 0) {
        std::cout << b << "," << n << "," << k << "," << rep;
        for (auto u : time)
          std::cout << "," << u;
        std::cout << "\n";
      }
    }
  }
}
