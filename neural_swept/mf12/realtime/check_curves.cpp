// Read-only probe. Includes the exact same time->state adapter as query.cpp.
// Stream per curve: uint32 n,m; float64 durations[n], coeffs[n,6,3], times[m].
// Output: float64 duration, followed by float64 samples[m,6] (pose and velocity).
#include "compat/utils/NURBS.hpp"
#include <cstdint>
#include <cstdio>

int main() {
    std::uint32_t n, m;
    while (std::fread(&n,sizeof(n),1,stdin)==1) {
        if (std::fread(&m,sizeof(m),1,stdin)!=1 || !n || n>10000 || !m || m>100000) return 2;
        std::vector<double> dt(n), c(n*18), ts(m);
        for (auto* buf : {&dt,&c,&ts})
            if (std::fread(buf->data(),sizeof(double),buf->size(),stdin)!=buf->size()) return 3;
        const Bspline traj(n,c.data(),dt.data());
        const double end=traj.getTotalDuration();
        if (std::fwrite(&end,sizeof(double),1,stdout)!=1) return 4;
        for (double s: ts) {
            Eigen::Vector3d p,v;
            traj.getPosAndVel(s,p,v);
            if (traj.getPos(s)!=p || traj.getVel(s)!=v || !p.allFinite() || !v.allFinite()) return 5;
            if (std::fwrite(p.data(),sizeof(double),3,stdout)!=3 ||
                std::fwrite(v.data(),sizeof(double),3,stdout)!=3) return 6;
        }
        if (std::fflush(stdout)!=0) return 7;
    }
    return std::ferror(stdin) ? 8 : 0;
}
