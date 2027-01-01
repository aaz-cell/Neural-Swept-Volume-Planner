// Bridge only. All search, bundle and line-search code comes from upstream lmbm*.
#include "lmbm.h"
#include <algorithm>
#include <cmath>
#include <atomic>

namespace {
using Objective = double (*)(int,const double *,double *);
struct State { Objective f; int limit; int callbacks=0; bool invalid=false; };
std::atomic_flag busy = ATOMIC_FLAG_INIT;
double evaluate(void *ptr,const double *x,double *g,int n) {
    State &s=*static_cast<State*>(ptr);
    ++s.callbacks;
    double fx=s.f(n,x,g);
    if(!std::isfinite(fx)||!std::all_of(g,g+n,[](double a){return std::isfinite(a);})) {
        s.invalid=true;
        std::fill_n(g,n,0.);
        return 1e60;
    }
    return fx;
}
int progress(void *ptr,const double *,int k) {
    State &s=*static_cast<State*>(ptr);
    return s.invalid||k>=s.limit;
}
}
extern "C" __attribute__((visibility("default"))) int
mf12_optimize(int n,double *x,Objective f,int maxiter) {
    if(!x||!f||n<1||n>1000000||maxiter<1||maxiter>10000) return -10001;
    // upstream lmbm.cpp stores global callback state and cannot be reentered.
    if(busy.test_and_set()) return -10002;
    State s{f,maxiter};
    lmbm::lmbm_parameter_t p;
    p.max_iterations=maxiter;
    p.max_evaluations=std::min(p.max_evaluations,10*maxiter+10);
    double cost=0;
    int status=lmbm::lmbm_optimize(n,x,&cost,evaluate,&s,progress,&p);
    busy.clear();
    return s.invalid?-10003:status;
}
