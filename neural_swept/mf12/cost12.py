"""Microbenchmarks separate from online results. Empty call includes manager setup."""
import os
import numpy as np
from time import perf_counter_ns
from tasks12 import ROOT, partition, coeff
from bridge12 import query, ENGINES, optimize
from protocol import write


def measure(fn, name, engine, repeats=250):
    elapsed=[]
    for i in range(repeats+15):
        tic=perf_counter_ns()
        fn()
        if i>=15:
            elapsed.append((perf_counter_ns()-tic)/1e3)
    return dict(engine=engine,kind=name,n=repeats,cpu=min(os.sched_getaffinity(0)),
                mean_us=np.mean(elapsed),p50_us=np.median(elapsed),p95_us=np.percentile(elapsed,95))


def main():
    t=np.asarray([1.,1.])
    c=coeff(np.asarray([[0.,-.42,0.],[1.,0.,0.],[2.,-.42,0.]]),t)
    b=partition("rect")[0]
    stats=[]
    for engine in ENGINES:
        for name,p in (("setup",np.empty((0,2))),("outside",np.array([[1.08,.52]])),
                       ("inside",np.array([[1.08,.17]]))):
            stats.append(measure(lambda:query(engine,b,c,t,p),name,engine))
        stats.append(measure(lambda:optimize(engine,np.zeros(3),lambda v:(0.,np.zeros(3)),4),
                             "flat_callback",engine))
    write(ROOT/"smoke/overhead.csv",stats)


if __name__=="__main__":
    main()
