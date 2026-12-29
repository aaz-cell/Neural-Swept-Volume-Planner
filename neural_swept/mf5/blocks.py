"""Fixed-linearization microbenchmark. No inference about independent nonlinear feasibility."""

from repair import *
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import csr_matrix


def micro(i, pool, converged=False):
    scene, _ = make5("test", i)
    name, q, t, o = scene
    c, a = initial(scene, Counter())
    l = Lift(t, windows(a, t, 0))
    if len(l.blocks) < 2:
        return []
    G, b, r, scale = linear(
        a, l, t, np.linalg.norm(partition(name)[0], axis=1).max(), Counter()
    )
    blocks = []
    used = np.zeros(len(G), int)
    for lo, hi, j, J in l.blocks:
        cols = slice(j.start * 3, j.stop * 3)
        ix = np.any(G[:, cols] != 0, axis=1)
        used += ix
        blocks.append((G[ix, cols], b[ix], r[cols]))
    # Zero rows contribute constants. Coupled rows would invalidate decomposition.
    assert used.max(initial=0) <= 1

    def one(args):
        g, y, h = args
        if converged == "osqp" and len(y):
            # Eliminate nonnegative quadratic slack only in the L-BFGS-B runs.
            n, m = len(h), len(y)
            model = osqp.OSQP()
            P = sparse.diags(np.r_[np.ones(n), np.full(m, 200.0)], format="csc")
            A = sparse.vstack(
                [sparse.eye(n + m), sparse.hstack([csr_matrix(g), sparse.eye(m)])],
                format="csc",
            )
            model.setup(
                P=P,
                q=np.zeros(n + m),
                A=A,
                l=np.r_[-h, np.zeros(m), y],
                u=np.r_[h, np.full(2 * m, np.inf)],
                verbose=False,
                eps_abs=1e-8,
                eps_rel=1e-8,
                polishing=True,
                max_iter=30000,
            )
            sol = model.solve(raise_error=True)
            return sol.x[:n]
        if converged and len(y):

            def loss(x):
                v = (y - g @ x).clip(0)
                return 0.5 * x @ x + 100 * v @ v, x - 200 * v @ g

            sol = minimize(
                loss,
                np.zeros_like(h),
                jac=True,
                bounds=list(zip(-h, h)),
                method="L-BFGS-B",
                options=dict(maxiter=500, gtol=1e-9, ftol=1e-14),
            )
            return sol.x
        return correct(g, y, h, Counter()) if len(y) else np.zeros_like(h)

    def solve(k):
        if k == "dense":
            return one((G, b, r))
        if k == "csr":
            return one((csr_matrix(G), b, r))
        return np.concatenate(list((pool.map if k == "parallel" else map)(one, blocks)))

    def cost(x):
        return 0.5 * x @ x + 100 * np.square(np.maximum(b - G @ x, 0)).sum()

    ref = solve("dense")
    result = []
    for j in ([1] if converged else range(4)):
        for k in np.random.default_rng(i * 4 + j).permutation(
            ["dense", "blocks"] if converged else ["dense", "csr", "blocks", "parallel"]
        ):
            tick = clock()
            x = solve(k)
            ms = (clock() - tick) * 1000
            if j:
                result.append(
                    dict(
                        id=i,
                        rep=j,
                        key=str(k),
                        ms=ms,
                        n=len(t),
                        blocks=len(blocks),
                        constraints=len(b),
                        constant=sum(used == 0),
                        dim=len(r),
                        density=np.count_nonzero(G) / G.size,
                        objective=cost(x),
                        gap=cost(x) - cost(ref),
                        max_delta=abs(x - ref).max(),
                    )
                )
    return result


def reference():
    with ThreadPoolExecutor(2) as pool:
        rows = [r for i in range(160) for r in micro(i, pool, "osqp")]
    save5("blocks_qp", rows)
    print(
        "QP max gap",
        max(abs(r["gap"]) for r in rows),
        max(r["max_delta"] for r in rows),
    )


if __name__ == "__main__":
    reference()
    with ThreadPoolExecutor(2) as pool:
        rows = [r for i in range(160) for r in micro(i, pool)]
    with ThreadPoolExecutor(2) as pool:
        checked = [r for i in range(160) for r in micro(i, pool, True)]
    save5("blocks_tight", checked)
    print(
        "tight",
        max(abs(r["gap"]) for r in checked),
        max(r["max_delta"] for r in checked),
    )
    save5("blocks", rows)
    for k in sorted(set(r["key"] for r in rows)):
        a = [r for r in rows if r["key"] == k]
        print(
            k,
            len(a) // 3,
            np.mean([r["ms"] for r in a]),
            max(abs(r["gap"]) for r in a),
            max(r["max_delta"] for r in a),
        )
