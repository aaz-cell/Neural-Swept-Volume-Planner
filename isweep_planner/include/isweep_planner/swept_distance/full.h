#pragma once
#include "oracle.h"
namespace isweep_planner {
namespace swept {
// 原管理器已绑定整条 MINCO 轨迹，不能直接把任意局部窗口当作已绑定轨迹。
// 返回值 u 统一为归一化时间，go 是世界查询点梯度。保留原后端原生梯度供 MINCO
// 链式求导。
template <class Manager> struct FullSVSDF {
  Manager &manager;
  template <class Traj>
  Answer query(Traj &traj, const Eigen::Vector3d &o, double &seconds,
               Eigen::Vector3d &native) const {
    auto begin = Clock::now();
    Answer r;
    r.d = manager.template getTrueSDFofSweptVolume<true>(o, seconds, native,
                                                         false);
    r.valid = std::isfinite(r.d) && std::isfinite(seconds) &&
              native.allFinite() && manager.traj_duration > 0;
    if (r.valid) {
      r.u = seconds / manager.traj_duration;
      r.go = native.head<2>();
      if (r.d >= 0)
        r.go = R(traj.getPos(seconds).z()) * r.go;
    }
    r.elapsed = ms(begin);
    return r;
  }
};
} // namespace swept
} // namespace isweep_planner
