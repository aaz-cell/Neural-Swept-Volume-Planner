"""Post-hoc window and capability diagnostics. Never used for model selection."""

from net10 import *
from types import FunctionType


def wide(sc, s):
    st = begin(sc, s)
    return State(sc, st.c, st.a, Lift(sc[2], windows(st.a, sc[2], 3)))


wide_run = FunctionType(
    repair.__code__,
    dict(repair.__globals__, begin=wide),
    repair.__name__,
    repair.__defaults__,
)


def probe(job):
    (i,) = job
    sc, m = sample("test", i)
    st = begin(sc, Counter())
    G, b, r, _ = st.lin

    def obj(z):
        h = (b - G @ z).clip(0)
        return 0.5 * h @ h, -h @ G

    if len(b):
        v = minimize(
            obj,
            np.zeros_like(r),
            jac=True,
            bounds=np.c_[-r, r],
            method="L-BFGS-B",
            options=dict(maxiter=500, gtol=1e-9, ftol=1e-14),
        )
        solved = int(v.success)
        slack = np.sqrt(2 * v.fun)
    else:
        solved = 1
        slack = 0.0
    a = wide(sc, Counter())
    rows = []
    for k in ["C0", "C5", "C6"]:
        x, _ = wide_run(sc, k, np.inf)
        rows.append(
            dict(
                idx=i,
                method=k,
                slack_l2=slack,
                converged=solved,
                dof=len(r),
                wide=len(a.lin[2]),
                **x
            )
        )
    return rows


if __name__ == "__main__":
    write(
        "window",
        [
            r
            for part in runbatch("wide", [(i,) for i in range(500)], probe)
            for r in part
        ],
    )
