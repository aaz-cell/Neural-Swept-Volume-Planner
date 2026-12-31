"""Offline adjudication of the single old indeterminate horizon.

A cubic spline remains a piecewise quintic with two zero coefficients.
A shared stretch enters velocity cones exactly. Acceleration cones use a
lower tangent of stretch^2 so every accepted linearized move has a valid
bound at the chosen knots. The swept geometry, intermediate velocities,
unrounded end states and degree restrictions are verified separately.
No outcomes from this retrospective diagnosis are inputs to planning.
"""

import os, sys

os.environ.setdefault("MF11_TUBE", "axial")
from spline11 import *
import dyadic11
from scipy import sparse as sp
from scipy.signal import find_peaks
import clarabel as cb

ROOT = OUT / "cones"


def instance():
    uid = "random.random512-25-0.map.1712"
    task = next(j for j in old.spec() if j[1] == uid.split(".", 1)[1].rsplit(".", 1)[0])
    g, data = load(task)
    meta, sc = next((m, v) for m, v in data if key(m) == uid)
    assert (
        sc[0] == "U" and meta["front"] == "repair" and abs(sum(sc[2]) - 45.6) < 1.0e-10
    )
    q = np.load(OUT / "splines" / "last_240_160_25.npz", allow_pickle=False)["x"]
    assert abs(q[[0, -1]] - sc[1][[0, -1]]).max() < 1.0e-9
    return g, sc, q


def insert(x):
    y = np.empty((2 * len(x) - 3, 3))
    y[::2] = (x[1:] + x[:-1]) * 0.5
    y[1::2] = (x[:-2] + 6 * x[1:-1] + x[2:]) * 0.125
    return y


def support(m, dt, degree=0):
    """Evaluate the cubic cardinal basis at arbitrary normalized knot indices."""
    t = np.asarray(dt)
    i = t.astype(int).clip(0, m - 1)
    p = np.arange(4)
    factors = np.prod([p - j for j in range(degree)], axis=0) if degree else 1
    w = (factors * (t - i)[:, None] ** np.maximum(p - degree, 0.0)) @ TENSOR
    return sp.csr_matrix(
        (w.ravel(), (np.arange(len(t)).repeat(4), (i[:, None] + p).ravel())),
        shape=(len(t), m + 3),
    )


def landmarks(s, x, samples=32):
    # Use local minima as cuts, alongside the regular mesh. All final proofs
    # use interval subdivision. This scan may omit constraints.
    n = len(x) - 3
    sample = s.query(matrices(n, samples)[0] @ x, 0.17, 1)[:, 0]
    active = find_peaks(-sample, height=-0.118)[0]
    critical = np.column_stack((active - 1, active, active + 1)).ravel() / samples
    return np.unique(np.r_[np.arange(n * 3) / 3, critical, np.array([n])]), sample.min()


def maximum_speeds(x, total, k=16):
    n = len(x) - 3
    h = total / n
    M, V, A = matrices(n, k)
    v = V @ x / h
    a = A @ x / (h * h)
    return np.array(
        [
            np.linalg.norm(v[:, :2], axis=1).max() / 1.25,
            abs(v[:, 2]).max() / 2.1,
            np.linalg.norm(a[:, :2], axis=1).max() / 1.55,
            abs(a[:, 2]).max() / 4.5,
        ]
    )


def exchange(s, x, total, radius, buffer=0.0007, safety=1.0e-4):
    n = len(x) - 3
    h = total / n
    times, near = landmarks(s, x, 48)
    M = support(n, times)
    hit = s.query(M @ x, 0.158, 6)
    ii, jj = np.nonzero(hit[:, :, 0] < 0.157999)
    hit = hit[ii, jj]
    count = len(ii)
    V = support(n, np.arange(n * 4) / 4, 1) / h
    A = support(n, np.arange(n + 1), 2) / (h * h)
    cols = x.size - 18
    # Decision variables: changes in interior poses, signed change in
    # duration divided by total, and one positive slack per active plane.
    B = jac(M[ii], hit[:, [NX, NY, YAW]])[:, 9:-9]
    I = sp.eye(count)

    def padded(B, z=0, slack=None):
        return sp.hstack(
            [
                B,
                sp.csc_matrix(np.broadcast_to(z, (B.shape[0],))[:, None]),
                sp.csc_matrix((B.shape[0], count)) if slack is None else slack,
            ],
            format="csc",
        )

    u = np.tile([radius, radius, 2.4 * radius], len(x) - 6)
    tau = maximum_speeds(x, total)
    a = max(tau[:2].max(), np.sqrt(tau[2:].max()), 0.92)
    w = sp.eye(cols)
    full = sp.eye(cols + count + 1, format="csc")
    mats = [padded(-B, 0, -I), -full[cols + 1 :], full[: cols + 1], -full[: cols + 1]]
    rhs = [hit[:, 0] - (SAFE + buffer), np.zeros(count), np.r_[u, 1.0], np.r_[u, 0.25]]
    qms = []
    qrs = []
    cones = []
    for i, D, limit in [(1, V, (1.25, 2.1)), (2, A, (1.55, 4.5))]:
        v, j = np.asarray(limit) * (1.0 - safety)
        m = D.shape[0]
        d = D @ x
        offset, slope = (1.0, 1.0) if i == 1 else (2 * a - a * a, 2 * a)
        W = sp.kron(D, sp.identity(3), format="csr")[:, 9:-9]
        J = W[2::3]
        for sign in (-1.0, 1.0):
            mats.append(padded(sign * J, -j * slope))
            rhs.append(j * offset - sign * d[:, 2])
        # q=B-A*dq. Every group of three rows is one second order cone.
        selector = sp.csr_matrix([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        K = sp.kron(D, selector, format="csr")[:, 9:-9]
        qms.append(padded(K, np.tile([-v * slope, 0.0, 0.0], m)))
        qrs.append(np.c_[np.full(m, v * offset), d[:, :2]].ravel())
        cones.extend(cb.SecondOrderConeT(3) for _ in range(m))
    constraints = [cb.NonnegativeConeT(sum(map(len, rhs)))] + cones
    mat = sp.vstack(mats + qms, format="csc")
    rhs = np.concatenate(rhs + qrs)
    mat.eliminate_zeros()
    hess = sp.diags(
        np.r_[
            np.tile([1.0, 1.0, 0.2], len(x) - 6) * 0.15 / n, 1.0e-3, np.full(count, 1.0)
        ],
        format="csc",
    )
    lin = np.r_[np.zeros(cols), 1.0, np.full(count, 0.04)]
    cfg = cb.DefaultSettings()
    cfg.verbose = False
    cfg.max_iter = 120
    cfg.max_threads = 1
    cfg.direct_solve_method = "qdldl"
    cfg.tol_feas = cfg.tol_gap_abs = cfg.tol_gap_rel = 2.0e-9
    result = cb.DefaultSolver(hess, lin, mat, rhs, constraints, cfg).solve()
    if str(result.status) not in ("Solved", "AlmostSolved"):
        raise ArithmeticError((result.status, result.r_prim, result.r_dual))
    z = np.array(result.x)
    dx = np.zeros_like(x)
    dx[3:-3] = z[:cols].reshape(-1, 3)
    a = 1.0 + z[cols]
    assert np.linalg.norm(dx, ord=np.inf) < 6 * radius and np.isfinite(a)
    y = x + dx
    gates = maximum_speeds(y, a * total, 4)
    assert np.max(gates) < 1.00001, (gates, a, result.r_prim)
    return y, dict(
        stretch=a,
        required=total * a,
        rows=count,
        slack=sum(z[cols + 1 :]),
        near=near,
        max_delta=abs(dx).max(),
        solver_ms=1000.0 * result.solve_time,
        qp_status=str(result.status),
        iterations=int(result.iterations),
        residual=result.r_prim,
    )


def checks(g, sc, x):
    name, q, t0, _ = sc
    p = partition(name)[0]
    T = t0.sum()
    n = len(x) - 3
    c, t = power(x, T / n)
    speed = maximum_speeds(x, T, 16)
    s = Solid(p, g, gate=1)
    code, info = limits(c, t)
    cv, v, z, _ = s.check(c, t, depth=16)
    row = dict(zip(("speed", "omega", "acc", "alpha"), speed))
    row.update(
        velocity_upper=int(min(code)),
        area=int(cv),
        lower=z[0],
        upper=z[1],
        n=n,
        decision="pending",
    )
    if cv != 1 or min(code) != 1:
        return row, None
    c, t = restrict(c, t, t0)
    b = joints(c, t)
    err = max(
        abs(b[0, -1] - bc0(q)[3:]).max(),
        abs(b[1, 0] - bc0(q)[:3]).max(),
        abs(b[0, :-1] - b[1, 1:]).max(),
    )
    assert err < 1.0e-7 and abs(sum(t) - T) < 1.0e-8
    status = int(s.check(c, t, depth=16)[0])
    code = int(min(limits(c, t)[0]))
    why, info = audit(g, (name, q, t, None), c)
    cr, lo, hi, calls, peak = threshold(g, p, c, t)
    di = dyadic11.verify(g, p, c, t, limit=10000000)
    row.update(
        join=err,
        area_final=status,
        dynamic_final=code,
        review=why,
        independent=cr,
        interval=di["status"],
        indep_lower=lo,
        indep_upper=hi,
        integer_nodes=di["intervals"],
        clearance=info.get("lower"),
    )
    if code == status == 1 and why == cr == di["status"] == "ok" and lo >= SAFE:
        row["decision"] = "certified"
        return row, (c, t)
    row["decision"] = "rejected"
    return row, None


def test():
    rng = np.random.default_rng(116101)
    rows = []
    for n in [6, 12, 240]:
        x = rng.normal(size=(n + 3, 3))
        x[:3] = x[0]
        x[-3:] = x[-1]
        tests = np.unique(np.r_[np.arange(0, n, 0.25), rng.uniform(0, n, 100), n])
        for d in range(3):
            a = support(n, tests, d) @ x
            b = (support(2 * n, tests * 2, d) @ insert(x)) * 2**d
            error = abs(a - b).max()
            assert error <= 1.0e-10
            k = matrices(n, 4)[d] @ x
            assert abs(k - support(n, np.arange(0, n, 0.25), d) @ x).max() < 1.0e-10
            rows.append(dict(n=n, degree=d, maxerr=error))
    write(ROOT / "tests.csv", rows)
    print("knot refinement", max(v["maxerr"] for v in rows))


def save(path, **data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    atomic(path, buf.getvalue())


def run():
    pin()
    test()
    if dyadic11.tube != "axial":
        raise ValueError("MF11_TUBE=axial required")
    g, sc, x = instance()
    s = Solid(partition(sc[0])[0], g, gate=1)
    T = sc[2].sum()
    rows = []
    for stage in range(3):
        if stage:
            x = insert(x)
        print(stage, len(x), maximum_speeds(x, T), landmarks(s, x)[1], flush=True)
        for j in range(28):
            log = ROOT / f"candidate_{stage}_{j}.npz"
            if log.exists():
                z = np.load(log, allow_pickle=False)
                x = z["x"]
                row = json.loads(str(z["row"]))
                rows.append(row)
                if row["decision"] == "certified":
                    return
                continue
            radius = 0.038 * (0.6 ** min(j // 6, 3))
            tic = now()
            try:
                x, qp = exchange(s, x, T, radius)
            except ArithmeticError as err:
                print(err, flush=True)
                break
            row, answer = checks(g, sc, x)
            row.update(qp, j=j, total_ms=ms(tic), stage=stage)
            rows.append(row)
            write(ROOT / "history.csv", rows)
            print(
                j,
                "need",
                round(qp["required"], 6),
                "before",
                round(qp["near"], 6),
                "peak",
                round(maximum_speeds(x, T).max(), 5),
                "slack",
                round(qp["slack"], 8),
                "guard",
                row["area"],
                round(row["total_ms"], 1),
                flush=True,
            )
            if answer is not None:
                save(ROOT / "certified.npz", c=answer[0], t=answer[1])
            save(log, x=x, row=json.dumps(row))
            if answer is not None:
                return


if __name__ == "__main__":
    run()
