// Bind off-line MF12 queries to the official ZJU FAST Lab Implicit-SVSDF-Planner.
// Polygon and SweptVolumeManager are upstream classes, not reimplemented here.
#include <swept_volume/sw_manager.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace {
using Poly = Eigen::Matrix<double,Eigen::Dynamic,2,Eigen::RowMajor>;
struct Borrowed {
    SweptVolumeManager &manager;
    ~Borrowed() { manager.current_robot_shape = nullptr; }
};
}
extern "C" __attribute__((visibility("default")))
int mf12_query(int nv, const double *vertices_xy, int n, const double *c, const double *t,
               int m, const double *points_xy, int mode, double *out) {
    if (m < 0 || (m && !out)) return 1;
    if (m) std::fill_n(out, 4L*m, std::numeric_limits<double>::quiet_NaN());
    if (nv<3 || n<1 || !vertices_xy || !c || !t || (m && !points_xy) || mode<0 || mode>1) return 1;
    try {
        Eigen::Map<const Poly> vertices(vertices_xy,nv,2);
        if(!vertices.allFinite()) return 2;
        for(int i=0;i<nv;i++) if((vertices.row(i)-vertices.row((i+1)%nv)).squaredNorm()==0) return 2;
        if (!std::all_of(t,t+n,[](double a){return a>0 && std::isfinite(a);}) ||
            !std::all_of(c,c+18L*n,[](double a){return std::isfinite(a);}) ||
            std::accumulate(t,t+n,0.)>=300.) return 3; // upstream updateTraj rejects >=300 s
        Config config{};
        config.threads_num = 1;
        config.poly_params = {0.,0.,0.};
        shape::Polygon polygon(config, vertices);
        SweptVolumeManager manager(config);
        manager.map_kernel = nullptr;
        manager.current_robot_shape = &polygon;
        Borrowed guard{manager};
        Trajectory<5> trajectory;
        for(int i=0; i<n; i++) {
            Eigen::Map<const Eigen::Matrix<double,3,6>> a(c+18L*i);
            trajectory.emplace_back(t[i],a.rowwise().reverse());
        }
        manager.updateTraj(trajectory);
        for(int j=0; j<m; j++) {
            Eigen::Vector3d q(points_xy[2*j],points_xy[2*j+1],0.);
            if(!q.allFinite()) continue;
            Eigen::Vector3d g = Eigen::Vector3d::Zero();
            double ts=0.;
            double d = mode ? manager.getTrueSDFofSweptVolume<true>(q,ts,g,false)
                            : manager.getSDFofSweptVolume<false,true>(q,ts,g);
            if(!std::isfinite(d) || !std::isfinite(ts) || !g.allFinite()) continue;
            // GSIP computes a world vector (cor_point-pos_eva). Other paths return
            // getGradPrelAtTimeStamp in the local frame. See sw_manager.hpp:844-867,916-1017.
            if(!mode || d>0.) g=Eigen::AngleAxisd(trajectory.getPos(ts).z(),Eigen::Vector3d::UnitZ())*g;
            out[4*j]=d; out[4*j+1]=ts; out[4*j+2]=g.x(); out[4*j+3]=g.y();
        }
        return 0;
    } catch(...) { return 4; }
}
