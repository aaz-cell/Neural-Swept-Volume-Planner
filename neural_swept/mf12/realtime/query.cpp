#include <swept_volume/swept_volume_manager.hpp>
#include "polygon.hpp"
// Generated verbatim from the pinned upstream implementation.
#include "upstream_backend.inc"

extern "C" __attribute__((visibility("default")))
int mf12_query(int nv,const double* vertices_xy,int n,const double* c,const double* t,
               int m,const double* points_xy,int mode,double* out) noexcept {
    if(n<1 || nv<3 || !c || !t || !vertices_xy || m<0 || (m && (!points_xy || !out))
       || mode<0 || mode>1) return 1;
    if(m) std::fill_n(out,4UL*m,std::numeric_limits<double>::quiet_NaN());
    try {
        const auto finite=[](double x){return std::isfinite(x);};
        if(!std::all_of(c,c+18UL*n,finite) ||
           !std::all_of(vertices_xy,vertices_xy+2UL*nv,finite) ||
           !std::all_of(t,t+n,[](double x){return x>0;})) return 2;
        auto curve=std::make_shared<Bspline>(n,c,t);
        // Upstream updateBsplineTraj silently skips duration initialization at >=300 s.
        if(!(curve->getTotalDuration()<300)) return 3;
        ros::NodeHandle nh;
        auto shape=std::make_shared<Polygon>(nh,nv,vertices_xy);
        sv_manager s(nullptr,shape);
        s.updateBsplineTraj(curve);
        for(int i=0;i<m;++i) {
            const Eigen::Vector3d p(points_xy[2*i],points_xy[2*i+1],0.);
            if(!p.allFinite()) continue;
            Eigen::Vector3d g, cor;
            double ts=0.;
            const double d = mode ?
                s.getTrueSDFofBsplineSweptVolume<true>(p,ts,g,false,cor) :
                s.getSDFofBsplineSweptVolume<false,true>(p,ts,g);
            if(!std::isfinite(d) || !std::isfinite(ts) || !g.allFinite()) continue;
            // Upstream's GSIP branch already returns a world-frame unit vector.
            // The outside branch (also all of mode 0) returns the local SDF gradient.
            if(mode==0 || d>0)
                g=Eigen::AngleAxisd(curve->getPos(ts).z(),Eigen::Vector3d::UnitZ())*g;
            out[4*i]=d; out[4*i+1]=ts; out[4*i+2]=g.x(); out[4*i+3]=g.y();
        }
    } catch(...) { return 4; }
    return 0;
}
