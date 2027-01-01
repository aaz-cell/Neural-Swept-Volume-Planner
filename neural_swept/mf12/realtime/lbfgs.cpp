#include <iostream>
#include <utils/lbfgs.hpp>

// Official bundled solver, on a caller-provided objective. This is NOT the
// native objective. The native end-to-end path is a separate executable.
using Objective = double(*)(int,const double*,double*);
namespace {
struct Context { Objective f; };
double evaluate(void* p,const Eigen::VectorXd& x,Eigen::VectorXd& g) {
    auto& ctx=*static_cast<Context*>(p);
    const double f=ctx.f(static_cast<int>(x.size()),x.data(),g.data());
    if(!std::isfinite(f) || !g.allFinite()) throw lbfgs::LBFGSERR_INVALID_FUNCVAL;
    return f;
}
}
extern "C" __attribute__((visibility("default")))
int mf12_optimize(int n,double* x,Objective f,int maxiter) noexcept {
    if(!x || !f || n<=0 || maxiter<=0) return lbfgs::LBFGSERR_INVALIDPARAMETERS;
    try {
        Eigen::VectorXd v=Eigen::Map<const Eigen::VectorXd>(x,n);
        if(!v.allFinite()) return lbfgs::LBFGSERR_INVALIDPARAMETERS;
        Context ctx{f};
        // TrajOptimizer::optimize_lbfgs, except for explicit iteration cap.
        lbfgs::lbfgs_parameter_t p;
        p.mem_size=16; p.max_iterations=maxiter; p.g_epsilon=0.001; p.max_linesearch=16;
        double fx=0.;
        const int rc=lbfgs::lbfgs_optimize(v,fx,&evaluate,nullptr,nullptr,&ctx,p);
        Eigen::Map<Eigen::VectorXd>(x,n)=v;
        return rc;
    } catch(decltype(lbfgs::LBFGSERR_INVALID_FUNCVAL) e) { return e; }
      catch(...) { return lbfgs::LBFGSERR_UNKNOWNERROR; }
}
