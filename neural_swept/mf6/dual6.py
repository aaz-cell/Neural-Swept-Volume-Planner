import numpy as np, osqp, os, csv, time, json
from pathlib import Path
from scipy import sparse
from scipy.optimize import minimize
from collections import Counter, defaultdict
from time import perf_counter as now

root = Path(__file__).resolve().parents[2]
out = Path(os.getenv("MF6_OUT", root / "results/mf6")).resolve()
models6 = Path(os.getenv("MF6_MODEL", root / "models/mf6")).resolve()
for f in (out, models6):
    f.mkdir(exist_ok=True, parents=True)


def save6(k, rows):
    path = out / (k + ".csv")
    with path.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def rows6(k):
    with (out / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


rho = 200.0


def exact(G, b, r):
    m, n = G.shape
    if not m:
        return np.zeros(n), np.zeros(0), 0
    P = sparse.diags(np.r_[np.ones(n), np.full(m, rho)], format="csc")
    A = sparse.vstack(
        [sparse.eye(n + m), sparse.hstack([sparse.csr_matrix(G), sparse.eye(m)])],
        format="csc",
    )
    solver = osqp.OSQP()
    solver.setup(
        P=P,
        q=np.zeros(n + m),
        A=A,
        l=np.r_[-r, np.zeros(m), b],
        u=np.r_[r, np.full(2 * m, np.inf)],
        verbose=False,
        eps_abs=1e-8,
        eps_rel=1e-8,
        polishing=True,
        max_iter=50000,
    )
    sol = solver.solve(raise_error=True)
    y = (-sol.y[-m:]).clip(0)
    assert np.max(abs(np.clip(G.T @ y, -r, r) - sol.x[:n])) < 2e-5
    return sol.x[:n], y, sol.info.iter


def analytic(G, b):
    return b.clip(0) / ((G * G).sum(1) + 1 / rho)


def step_size(G):
    return 1 / (abs(G).sum(0).max(initial=0) * abs(G).sum(1).max(initial=0) + 1 / rho)


def recover(G, y, r):
    return np.clip(G.T @ y, -r, r)


def dual(G, b, r, y):
    s = G.T @ y
    z = np.clip(s, -r, r)
    return b @ y - y @ y / (2 * rho) + 0.5 * z @ z - z @ s


def primal(G, b, z):
    h = (b - G @ z).clip(0)
    return 0.5 * z @ z + rho / 2 * (h @ h)


def residual(G, b, r, y, z):
    a = b - G @ z
    g = a - y / rho
    norm = lambda v: abs(v).max(initial=0)
    return dict(
        gap=primal(G, b, z) - dual(G, b, r, y),
        primal_res=norm(g.clip(0)),
        dual_res=max(norm(z - recover(G, y, r)), norm((-y).clip(0))),
        comp=norm(g * y),
        kkt=norm(y - rho * a.clip(0)),
        sat=np.mean(abs(z) >= r - 1e-8),
    )


def pg(G, b, r, y, K, acc=True, tol=0):
    if not len(y) or not K:
        return y, 0
    alpha = 1 / (np.linalg.norm(G, 2) ** 2 + 1 / rho) if tol else step_size(G)
    v = y
    t = 1.0
    for i in range(K):
        z = recover(G, v, r)
        x = np.maximum(0, v + alpha * (b - G @ z - v / rho))
        if tol and abs(x - v).max() < tol * alpha:
            return x, i + 1
        if acc and (v - x) @ (x - y) <= 0:
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            v = x + (t - 1) / tn * (x - y)
            t = tn
        else:
            v = x
            t = 1.0
        y = x
    return y, K


def check():
    rng = np.random.default_rng(610)
    rows = []
    from repair import correct

    for i in range(60):
        m = [0, 1, 3, 8, 16, 32][i % 6]
        n = [3, 9, 24, 48][i // 6 % 4]
        G = rng.normal(size=(m, n)) / np.sqrt(n)
        b = rng.uniform(-0.08, 0.33, m)
        r = rng.uniform(0.03, 0.17, n)
        if m >= 3:
            G[1] = G[0]
            G[2] = -G[0]
            b[:3] = 0.12
        zs, ys, it = exact(G, b, r)
        y0 = rng.uniform(0.01, 1, m)
        h = 1e-6
        fd = np.array(
            [
                (dual(G, b, r, y0 + d) - dual(G, b, r, y0 - d)) / (2 * h)
                for d in np.eye(m) * h
            ]
        )
        err = abs(fd - (b - G @ recover(G, y0, r) - y0 / rho)).max(initial=0)
        for key in ["PD0", "PD1", "PD2", "PD3", "PD4", "tight", "tightPG"]:
            tic = now()
            if key == "PD0":
                s = Counter()
                z = correct(G, b, r, s)
                y = rho * (b - G @ z).clip(0)
                k = s["iters"]
            elif key == "PD1":
                z, y, k = exact(G, b, r)
            else:
                tight = key.startswith("tight")
                y, k = pg(
                    G,
                    b,
                    r,
                    analytic(G, b) if key == "PD4" else np.zeros(m),
                    200000 if tight else 10,
                    key not in ["PD2", "tightPG"],
                    2e-8 if tight else 0,
                )
                z = recover(G, y, r)
            ms = (now() - tic) * 1000
            d = residual(G, b, r, y, z)
            if key in ["tight", "tightPG", "PD1"]:
                assert d["gap"] < 1e-6 and d["kkt"] < 1e-4 and err < 1e-6, (i, key, d)
            rows.append(
                dict(
                    i=i,
                    m=m,
                    n=n,
                    key=key,
                    it=k,
                    ms=ms,
                    fd=err,
                    z_error=np.linalg.norm(z - zs),
                    p_error=primal(G, b, z) - primal(G, b, zs),
                    d_error=dual(G, b, r, ys) - dual(G, b, r, y),
                    **d
                )
            )
    save6("qp", rows)
    for k in sorted(set(r["key"] for r in rows)):
        v = [r for r in rows if r["key"] == k]
        print(
            k,
            len(v),
            max(r["gap"] for r in v),
            max(r["fd"] for r in v),
            np.mean([r["it"] for r in v]),
        )


if __name__ == "__main__":
    check()


def diagonal(G, b, r, y, K):
    """Diagonal majorizer for the negative dual by weighted Cauchy-Schwarz."""
    W = abs(G)
    alpha = 1 / (W @ W.sum(0) + 1 / rho)
    t = 1.0
    v = y
    for j in range(K):
        x = np.maximum(0, v + alpha * (b - G @ recover(G, v, r) - v / rho))
        if ((v - x) / alpha) @ (x - y) > 0:
            t = 1.0
            v = x
        else:
            u = (1 + np.sqrt(1 + 4 * t * t)) / 2
            v = x + (t - 1) / u * (x - y)
            t = u
        y = x
    return y, K
