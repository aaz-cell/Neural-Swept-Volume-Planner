"""Does solving the *same* finite active-row QP more accurately help?
Solver status is recorded separately. Only the true continuous gates can pass.
"""

import numpy as np
import osqp
import scipy.sparse as sp
from scipy.optimize import minimize
from integer11 import audit_window, paired11, check_map as _check, exact
from certified11 import plan, limits
from clock11 import Plan, Review
from repair11 import *

PARAM = json.loads(Path(__file__).with_suffix(".json").read_text())


def solve(G, b, r, reg, kind):
    m, n = G.shape
    if kind.startswith("cycle"):
        z, y, k = solve_qp(G, b, r, reg, int(kind[5:]))
        return z, y, k, "finite"
    if kind == "osqp":
        # unconstrained slack is equivalent: for fixed z, its minimum
        # squared norm is attained at (b - G z)_+ even without xi>=0.
        C = sp.bmat([[sp.csc_matrix(G), sp.eye(m)], [sp.eye(n), None]], format="csc")
        opt = osqp.OSQP()
        opt.setup(
            P=sp.diags(np.r_[np.full(n, reg), np.ones(m)], format="csc"),
            q=np.zeros(n + m),
            A=C,
            l=np.r_[b, -r],
            u=np.r_[np.full(m, np.inf), r],
            verbose=False,
            warm_starting=False,
            **PARAM["bounds"]["osqp"],
        )
        ans = opt.solve(raise_error=False)
        if ans.info.status not in ("solved", "solved inaccurate"):
            return np.zeros(n), np.zeros(m), ans.info.iter, "no_step"
        return (
            np.clip(ans.x[:n], -r, r),
            (-ans.y[:m] / reg).clip(0),
            ans.info.iter,
            ans.info.status,
        )
    if kind == "lbfgs":

        def f(z):
            v = (b - G @ z).clip(0)
            return 0.5 * (reg * (z @ z) + v @ v), reg * z - G.T @ v

        ans = minimize(
            f,
            np.zeros(n),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-r, r)),
            options=PARAM["bounds"]["lbfgs"],
        )
        # A finite, bounded iterate may still seed the next true check.
        z = np.clip(ans.x, -r, r)
        return (
            z,
            (b - G @ z).clip(0) / reg,
            ans.nit,
            ("solved" if ans.success else "finite_limit"),
        )
    raise ValueError(kind)


def quality(G, b, r, reg, z, y):
    residual = (b - G @ z).clip(0)
    cost = 0.5 * (z @ z + (residual @ residual) / reg)
    v = G.T @ y
    x = np.clip(v, -r, r)
    dual = y @ b - 0.5 * reg * (y @ y) + 0.5 * (x @ x) - v @ x
    return dict(
        obj=cost,
        lower=dual,
        gap=cost - dual,
        max_slack=np.max(residual, initial=0.0),
        avg_slack=np.mean(residual),
        projected=np.max(abs(x - z)),
        target=np.max(abs(y * reg - residual), initial=0.0),
    )


def factory(kind, seen, collect=None):
    def apply(c, t, J, s, h, conf, j):
        if kind.startswith("cycle") and collect is None:
            return step(c, t, J, s, h, replace(conf, sweeps=int(kind[5:])), j=j)
        assert (
            not conf.dynrow and not conf.smooth and conf.yaw == 1 and conf.mask == "all"
        )
        G = adjoint(h, J, s.radius)
        b = conf.target - h[:, DIST]
        r = np.minimum(conf.trust, 0.075 * np.minimum(t[:-1], t[1:]) ** 2).repeat(3)
        if collect is not None:
            collect(G, b, r, conf.reg, j)
        z, dual, k, status = solve(G, b, r, conf.reg, kind)
        seen[status] += 1
        assert (
            np.isfinite(z).all() and (np.abs(z) <= r).all() and np.isfinite(dual).all()
        )
        dq = z.reshape(-1, 3) / [1.0, 1.0, s.radius]
        return c + J @ dq, dict(
            rows=len(G),
            inner=k,
            active=int((dual > 1e-7).sum()),
            step_norm=np.linalg.norm(z),
            pred=np.min(h[:, DIST] + G @ z, initial=conf.band),
        )

    return apply


def measure(g, sc, name, method, cap):
    start = now()
    _check(g)
    cfg0 = cfg("fast_base", steps=PARAM["steps"], cap=cap)
    seen = collections.Counter()
    gate = Review(g)
    sol = {}
    r, c = plan(gate, sc, cfg0, solution=sol, correction=factory(method, seen))
    r.update(
        status_truncated=seen["finite_limit"] + seen["solved inaccurate"],
        invalid_step=seen["no_step"],
        inner_ms=r["ms"],
        third_inside=r["audit_ms"],
        audit_ms=0.0,
        review_poses=gate.n,
        review_pairs=gate.pairs,
    )
    p = None
    if c is not None:
        assert (
            r["success"]
            and r["lower"] >= SAFE
            and r["area_lower"] >= SAFE
            and name == sc[0]
        )
        t = sol["durations"]
        tic = now()
        status, info = limits(c, t)
        proof = exact.verify(g, partition(name)[0], c, t)
        r.update(
            integer_ms=ms(tic),
            integer_status=proof["status"],
            integer_pairs=proof["pairs"],
        )
        if proof["code"] != 1:
            r.update(success=0, reason="integer_" + proof["status"])
        elif not (status == 1).all():
            r.update(success=0, reason="continuous_limits")
        else:
            p = Plan(c, t)
    elapsed = ms(start)
    r.update(ms=elapsed, over=max(0.0, elapsed - cap))
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def audit(g, sc, name, k, r, p):
    audit_window(g, sc, name, "axial", r, p)


def test():
    from clock11 import dataset

    rng = np.random.default_rng(PARAM["seed"])
    rows = []

    def evaluate(G, b, r, reg, j):
        for k in PARAM["methods"]:
            tic = now()
            z, y, n, status = solve(G, b, r, reg, k)
            dt = ms(tic)
            v = quality(G, b, r, reg, z, y)
            assert v["gap"] >= -1.0e-8
            if k == "osqp":
                assert v["gap"] < 1.0e-4 and status == "solved", (v, status)
            rows.append(
                dict(
                    uid=uid,
                    step=j,
                    method=k,
                    iterations=n,
                    m=len(b),
                    n=len(r),
                    ms=dt,
                    state=status,
                    **v,
                )
            )

    for j, (m, n) in enumerate([(1, 3), (4, 3), (9, 12), (35, 12), (60, 42)] * 6):
        uid = "sim" + str(j)
        G = rng.normal(size=(m, n)) / np.sqrt(n)
        if m > 1:
            G[-1] = (-1 if j % 2 else 1) * G[0]
        b = rng.uniform(-0.14, 0.51, m)
        r = rng.uniform(0.05, 0.25, n)
        evaluate(G, b, r, 0.002, 0)
    count = 0
    for i, g, items in dataset("dev"):
        for meta, sc in items:
            if sc is None:
                continue
            uid = meta["uid"]
            count += 1
            a, u = plan(
                g,
                sc,
                cfg("fast_base", cap=1.0e6),
                correction=factory("cycle24", collections.Counter(), evaluate),
            )
            b, v = plan(g, sc, cfg("fast_base", cap=1.0e6))
            assert a["reason"] == b["reason"] and a["steps"] == b["steps"]
            if u is not None:
                assert np.array_equal(u, v)
    assert count == 327
    write(OUT / "subproblems.csv", rows)
    for (k,), v in group(rows, "method").items():
        print(
            k,
            len(v),
            np.percentile([r["gap"] for r in v], [50, 90, 99, 100]),
            np.mean([r["ms"] for r in v]),
            flush=True,
        )


def run(split, clock):
    paired11.compare(
        f"qp_{split}_{clock}",
        split,
        False,
        PARAM["methods"],
        PARAM["budgets"][clock],
        PARAM["seed"],
        measure,
        audit,
        stamp=PARAM,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        else:
            run(*k.split(":"))
