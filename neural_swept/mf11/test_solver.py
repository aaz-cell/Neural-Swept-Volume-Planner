from repair11 import *
from scipy.optimize import minimize


def run():
    rng = np.random.default_rng(1106)
    errors = []
    for m, n in [(1, 3), (10, 9), (8, 18), (24, 12), (64, 33)]:
        for rep in range(6):
            G = rng.normal(0, 1 / np.sqrt(n), size=(m, n))
            if rep % 2 and m > 1:
                G[-1] = (-1 if rep == 1 else 1) * G[0]
            b = rng.uniform(-0.15, 0.37, m)
            r = rng.uniform(0.12, 0.26, n)
            prior = rng.normal(0, 0.08, n)
            lam = 0.002

            def fun(z):
                v = (b - G @ z).clip(0)
                return (
                    0.5 * (z - prior) @ (z - prior) + 0.5 / lam * (v @ v),
                    z - prior - G.T @ v / lam,
                )

            result = minimize(
                fun,
                np.zeros(n),
                jac=True,
                bounds=list(zip(-r, r)),
                method="L-BFGS-B",
                options=dict(maxiter=10000, ftol=1e-14, gtol=1e-10, maxls=80),
            )
            for sweeps in (24, 30000):
                z, dual, k = solve_qp(G, b, r, lam, sweeps, prior)
                gap = fun(z)[0] - result.fun
                err = np.max(abs(z - result.x))
                assert np.max(abs(z) - r) < 1e-10 and np.min(dual) >= -1e-12
                if sweeps > 24:
                    assert abs(gap) < 1e-7 and err < 1e-4
                errors.append(
                    dict(m=m, n=n, rep=rep, sweeps=sweeps, iters=k, gap=gap, err=err)
                )
    write(OUT / "qp_checks.csv", errors)
    for steps in [24, 30000]:
        print(steps, max(abs(r["gap"]) for r in errors if r["sweeps"] == steps))
    # Check the lateral-chain dynamic program against exhaustive unary + edge + curvature scoring.
    import itertools

    q = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    s = Solid(partition("rect")[0], dots=[[1.12, 0.23], [2.4, -0.55]])
    t = 0.143
    k = 2
    w = 2.8
    z, val = ribbon(s, q, k, t, w)

    def score(x):
        v = q.copy()
        v[1:-1, 1] = x
        delta = np.diff(v[:, 1])
        p = np.vstack([v[1:], (v[1:] + v[:-1]) * 0.5])
        d = t - s.query(p, t)[:, 0]
        return (
            0.15 * x @ x
            + (1300 * d * d + 18 * d).sum()
            + 2.5 * (delta @ delta + delta[0] ** 2 + delta[-1] ** 2)
            + w * np.sum(np.diff(np.r_[0, delta, 0]) ** 2)
        )

    best = min(
        score(np.array(y))
        for y in itertools.product(
            np.arange(-k, k + 1) * (s.radius * 2 + 0.52) / k, repeat=2
        )
    )
    print("chain", best, val, score(z[1:-1, 1]))
    assert max(abs(best - val), abs(score(z[1:-1, 1]) - val)) < 1e-8


if __name__ == "__main__":
    run()


def regress_dynamic():
    rng = np.random.default_rng(1121)
    errs = []
    for i in range(150):
        n = int(rng.integers(2, 60))
        q = np.cumsum(rng.normal(size=(n + 1, 3)) * 0.32, axis=0)
        t = rng.uniform(0.6, 3, n) if i % 2 else rng.uniform(2.0, 4.0, n)
        c = coeff(q, t)
        if i % 7 == 0:
            c[1, 0, 1] += 0.001
        ok, y = valid_dynamics(c, t, True)
        ref = metrics(c, t)
        assert bool(ok) == dynamic_ok(ref)
        errs.append(
            max(abs(y - [ref[k] for k in "speed acc omega alpha join".split()]))
        )
    assert max(errs) < 1e-8
    print("dynamics cases", len(errs), "max error", max(errs))


if __name__ == "__main__":
    regress_dynamic()
