#pragma once
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utils/shape.hpp>

// New shape plugin, conforming to the official BasicShape local SDF interface.
// Exact segment projection, even-odd winding test. Gradient uses the same
// centered 1e-6 finite difference step as the upstream footprint classes.
class Polygon final : public BasicShape {
    struct Edge {
        Eigen::Vector2d a,d;
        double inv_squared;
    };
    std::vector<Edge> edges;
public:
    Polygon(ros::NodeHandle& nh, int n, const double* v):BasicShape(nh) {
        edges.reserve(n);
        for (int i=0; i<n; ++i) {
            Eigen::Vector2d a(v+2*i), b(v+2*((i+1)%n)), d=b-a;
            if (d.squaredNorm()==0) continue;
            edges.push_back({a,d,1./d.squaredNorm()});
        }
        if (edges.size() < 3) throw std::invalid_argument("degenerate polygon");
    }
    double getSDF(const Eigen::Vector3d& p) override {
        bool inside=false;
        double best=std::numeric_limits<double>::infinity();
        for (const auto& e: edges) {
            const Eigen::Vector2d u=p.head<2>()-e.a;
            const double s=std::clamp(u.dot(e.d)*e.inv_squared,0.,1.);
            best=std::min(best,(u-e.d*s).squaredNorm());
            if (((e.a.y()>p.y()) != (e.a.y()+e.d.y()>p.y())) &&
                (u.x()<u.y()*e.d.x()/e.d.y()))
                inside=!inside;
        }
        return (inside ? -1 : 1) * std::sqrt(best);
    }
    Eigen::Vector3d getonlyGrad1(const Eigen::RowVector3d& p) override {
        Eigen::Vector3d g=Eigen::Vector3d::Zero();
        for(int j=0;j<2;++j) {
            Eigen::Vector3d a=p.transpose(),b=a;
            a[j]+=1e-6; b[j]-=1e-6;
            g[j]=(getSDF(a)-getSDF(b))/2e-6;
        }
        return g;
    }
};
