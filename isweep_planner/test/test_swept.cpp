#include <isweep_planner/swept_distance/motion_change.h>
#include <random>
#include <cstdlib>
#include <isweep_planner/swept_distance/window_screen.h>
#include <ros/package.h>
#include <isweep_planner/swept_distance/minco_local.h>
#include <gtest/gtest.h>
#include <isweep_planner/core/trajectory_utils.h>
#include <isweep_planner/core/trajectory_footprint_validator.h>
#include <isweep_planner/env/grid_map.h>
#include <isweep_planner/swept_distance/neural.h>
#include <isweep_planner/swept_distance/selective.h>
using namespace isweep_planner;
using namespace isweep_planner::swept;
namespace {
const Polygon shape = {{-.1, -.25}, {.2, -.25}, {.2, .25},   {-.1, .25},
                       {-.1, .09},  {-.3, .09}, {-.3, -.09}, {-.1, -.09}};
const Polygon rect = {{-.6, -.25}, {.6, -.25}, {.6, .25}, {-.6, .25}};
TEST(Swept, MotionChangeCoversRotatingQuintics) {
  using C = Eigen::Matrix<double, 6, 3>;
  C a = C::Zero(), b = a;
  EXPECT_EQ(motionChange(a, 1, a, 1, .65), 0);
  EXPECT_TRUE(std::isinf(motionChange(a, 1, a, 2, .65)));
  std::mt19937 rng(174);
  std::uniform_real_distribution<double> u(-1., 1.);
  for (int i = 0; i < 100; i++) {
    double T = 1.1 + u(rng);
    for (int k = 0; k < 18; k++) {
      a.data()[k] = u(rng);
      b.data()[k] = a.data()[k] + .03 * u(rng);
    }
    double bound = motionChange(a, T, b, T, .65);
    for (int j = 0; j <= 100; j++) {
      Q x = Q::Zero(), y = x;
      for (int k = 5; k >= 0; k--) {
        x = x * (T * j / 100.) + a.row(k).transpose();
        y = y * (T * j / 100.) + b.row(k).transpose();
      }
      V o(.3, -.4);
      double d1 = queryPolygonSignedDistance(rect, body(x, o)).signed_distance;
      double d2 = queryPolygonSignedDistance(rect, body(y, o)).signed_distance;
      ASSERT_LE(std::abs(d1 - d2), bound + 1e-10);
    }
  }
}
TEST(Swept, WindowScreenMatchesFiveSamples) {
  for (const Polygon *poly : {&shape, &rect}) {
    WindowScreen screen(*poly);
    std::array<Q, 5> q;
    for (int j = 0; j < 5; ++j)
      q[j] = Q(.03 * j, -.02 * j, .43 * j);
    screen.reset(q);
    for (int x = -45; x <= 45; ++x)
      for (int y = -45; y <= 45; ++y) {
        V o(.025 * x, .025 * y);
        double d = 1e20;
        for (auto &pose : q)
          d = std::min(d, queryPolygonSignedDistance(*poly, body(pose, o))
                              .signed_distance);
        double ref = d - .035 - .04;
        double r = screen.lowerUntil(*poly, o, .035, .04, .12, .16);
        ASSERT_EQ(ref <= .12, r <= .12);
        ASSERT_EQ(ref <= .16, r <= .16);
      }
    EXPECT_GT(screen.excluded, 0u);
    EXPECT_LT(screen.evaluations, 5u * 91 * 91);
  }
  WindowScreen screen(rect);
  std::array<Q, 5> q;
  q.fill(Q::Zero());
  screen.reset(q);
  EXPECT_DOUBLE_EQ(screen.lowerUntil(rect, {0, .5}, 0, .125, .125, .125), .125);
}
TEST(Swept, InteriorAndGrazing) {
  Geometry g(shape, 64, 20);
  Window w{{-1, 0, 0}, {1, 0, 0}};
  for (double u : {0., 1.})
    EXPECT_GT(queryPolygonSignedDistance(shape, body(w.pose(u), V::Zero()))
                  .signed_distance,
              0);
  auto r = g.query(w, V::Zero());
  EXPECT_LT(r.d, 0);
  EXPECT_NEAR(r.u, .49, .02);
  EXPECT_NEAR(g.query(w, {0, .25}).d, 0, 1e-7);
  // 此处扫掠并集包含以原点为中心半径 .25 的圆，瞬时最深值却大于 -.25。
  EXPECT_GT(r.d, -.24);
  EXPECT_TRUE(screen(shape, w, V::Zero(), 0, 3, nullptr));
}
TEST(Swept, RotationAndTail) {
  Window w{Q::Zero(), {0, 0, M_PI}};
  EXPECT_LT(Geometry(rect, 64, 18).query(w, {0, .54}).d, 0);
  EXPECT_LT(Geometry(shape, 64, 18).query(w, {0, -.28}).d, 0);
  w.b.z() = 4 * M_PI;
  std::vector<double> ts;
  EXPECT_TRUE(screen(shape, w, {0, -.28}, 0, 3, &ts));
  EXPECT_GT(Geometry(shape, 128, 18).query(w, {0, -.28}).minima.size(), 2u);
}
TEST(Swept, Derivatives) {
  Geometry g(shape, 96, 22);
  Window w{{0, 0, .1}, {.2, .1, .35}};
  V o(.51, .16);
  auto r = g.query(w, o);
  for (int k = 0; k < 3; k++) {
    auto l = w, h = w;
    l.b[k] -= 1e-5;
    h.b[k] += 1e-5;
    EXPECT_NEAR((g.query(h, o).d - g.query(l, o).d) / 2e-5, r.gb[k], 1e-4);
  }
  Neural bad;
  EXPECT_FALSE(bad.load("/missing/model", shape));
}
Trajectory plan(Polygon cells, std::vector<Trajectory> *all) {
  nav_msgs::OccupancyGrid::Ptr m(new nav_msgs::OccupancyGrid);
  m->info.resolution = .05;
  m->info.width = 160;
  m->info.height = 120;
  m->data.resize(160 * 120);
  for (auto c : cells)
    m->data[int(c.x()) + 160 * int(c.y())] = 100;
  GridMap map;
  map.fromOccupancyGrid(m);
  FootprintModel robot;
  robot.setPolygon(shape);
  return optimize(
      "geometric_selective", map, shape, {{1, 3, 0}, {7, 3, 0}},
      [&](const Trajectory &t, double *ft, std::string *) {
        all->push_back(t);
        auto r = ValidateTrajectoryFootprint(map, robot, t, {});
        *ft = r.collision_time_sec;
        return r.valid;
      },
      []() { return false; });
}
TEST(Swept, ReuseAndContinuity) {
  std::vector<Trajectory> track;
  auto open = plan({}, &track);
  ASSERT_EQ(track.size(), 1u);
  auto t = plan({{50, 66}, {110, 53}}, &track);
  ASSERT_FALSE(t.empty());
  ASSERT_GT(track.size(), 2u);
  EXPECT_LT(t.sample(t.totalDuration() * .25).y, 3);
  EXPECT_GT(t.sample(t.totalDuration() * .75).y, 3);
  // 两障碍保护带释放 1..6、9..13。仅检查两端均固定的片段。
  for (int i : {7, 14}) {
    EXPECT_TRUE(t.pos_pieces.at(i).coeffs == open.pos_pieces.at(i).coeffs);
    EXPECT_TRUE(t.yaw_pieces.at(i).coeffs == open.yaw_pieces.at(i).coeffs);
    EXPECT_EQ(t.pos_pieces.at(i).duration, open.pos_pieces.at(i).duration);
  }
  EXPECT_LT((t.sample(0).position() - V(1, 3)).norm(), 1e-9);
  EXPECT_LT((t.sample(t.totalDuration()).position() - V(7, 3)).norm(), 1e-9);
  for (size_t i = 1; i < t.pos_pieces.size(); i++) {
    auto a = t.pos_pieces[i - 1], b = t.pos_pieces[i];
    double h = a.duration;
    EXPECT_LT((a.evaluate(h) - b.evaluate(0)).norm(), 1e-9);
    EXPECT_LT((a.velocity(h) - b.velocity(0)).norm(), 1e-9);
    EXPECT_LT((a.acceleration(h) - b.acceleration(0)).norm(), 1e-9);
    EXPECT_NEAR(t.yaw_pieces[i - 1].velocity(h), t.yaw_pieces[i].velocity(0),
                1e-9);
  }
}
TEST(Swept, LocalMINCO) {
  const std::string cfg=ros::package::getPath("isweep_planner")+"/config/minco_swept.yaml";
  const char *old=std::getenv("NS_CONFIG");
  std::string save=old?old:"";
  setenv("NS_CONFIG",cfg.c_str(),1);
  std::vector<Trajectory> track;
  auto tr=plan({{50,66},{110,53}},&track);
  if(save.empty()) unsetenv("NS_CONFIG"); else setenv("NS_CONFIG",save.c_str(),1);
  ASSERT_FALSE(tr.empty());
  ASSERT_GE(track.size(),2u);
  const auto& init=track.front();
  EXPECT_GT(ApproximateTrajectoryLength(tr),6.);
  EXPECT_LT(tr.sample(tr.totalDuration()*.25).y,3.);
  EXPECT_GT(tr.sample(tr.totalDuration()*.75).y,3.);
  EXPECT_TRUE(tr.pos_pieces.at(7).coeffs==init.pos_pieces.at(7).coeffs);
  for (size_t i=1;i<tr.pos_pieces.size();++i) {
    auto a=tr.pos_pieces[i-1],b=tr.pos_pieces[i]; double t=a.duration;
    EXPECT_GT(a.velocity(t).norm(),.05);
    EXPECT_LT((a.evaluate(t)-b.evaluate(0)).norm(),1e-8);
    EXPECT_LT((a.velocity(t)-b.velocity(0)).norm(),1e-8);
    EXPECT_LT((a.acceleration(t)-b.acceleration(0)).norm(),1e-8);
    EXPECT_NEAR(tr.yaw_pieces[i-1].velocity(t),tr.yaw_pieces[i].velocity(0),1e-8);
    EXPECT_NEAR(tr.yaw_pieces[i-1].acceleration(t),tr.yaw_pieces[i].acceleration(0),1e-8);
  }
}
TEST(Swept, MovingDanger) {
  std::vector<Trajectory> track;
  auto t = plan({{80, 66}, {80, 51}}, &track);
  ASSERT_FALSE(t.empty());
  ASSERT_GE(track.size(), 3u);
  // 第二个障碍物起初超出激活距离，第一次修正后进入激活带。
  Geometry g(shape, 64, 18);
  auto gap = [&](const Trajectory &tr) {
    double d = 1e9;
    for (size_t i = 0; i < tr.pos_pieces.size(); i++) {
      auto a = tr.pos_pieces[i];
      auto b = tr.yaw_pieces[i];
      auto q = [&](double u) {
        return Q(a.evaluate(u).x(), a.evaluate(u).y(), b.evaluate(u));
      };
      d = std::min(d, g.query({q(0), q(a.duration)}, {4.025, 2.575}).d);
    }
    return d - .05 / std::sqrt(2.);
  };
  EXPECT_GT(gap(track[0]), .12);
  EXPECT_LT(gap(track[1]), .12);
}
TEST(Swept, UnrepairableStart) {
  std::vector<Trajectory> track;
  EXPECT_TRUE(plan({{20, 60}}, &track).empty());
}
} // namespace
int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
