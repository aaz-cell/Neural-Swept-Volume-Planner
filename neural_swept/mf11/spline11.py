"""Offline fixed-horizon witnesses by sequential convex cubic-spline deformation.

Use only in the adjudication experiment. The time and knot count of the
intermediate iterates are free. The final polynomial is put back on exactly
the original time domain and must receive independent certificates.
"""

from ramp11 import *
import scipy.sparse as sp
import osqp
from solid11 import YAW, NX, NY

TENSOR = (
    np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]], float) / 6
)


def matrices(n, k):
    # Cardinal cubic B-splines in units of one time span.
    u = np.arange(k) / k
    i = np.repeat(np.arange(n * k), 4)
    j = np.repeat(np.arange(n), k * 4) + np.tile(np.arange(4), n * k)

    def mat(x):
        return sp.csr_matrix(
            (np.tile(x @ TENSOR, (n, 1)).ravel(), (i, j)), shape=(n * k, n + 3)
        )

    p = np.arange(4)
    return [
        mat(
            (np.prod([p - i for i in range(t)], axis=0) if t else 1.0)
            * u[:, None] ** np.maximum(0, p - t)
        )
        for t in range(3)
    ]


def power(x, h):
    n = len(x) - 3
    c = np.zeros((n, 6, 3))
    c[:, :4] = (
        TENSOR
        @ np.stack([x[i : i + n] for i in range(4)], axis=1)
        / h ** np.arange(4)[None, :, None]
    )
    return c, np.full(n, h)


def seed(p, n):
    d = np.diff(p, axis=0)
    effort = np.maximum(np.linalg.norm(d[:, :2], axis=1) / 1.25, abs(d[:, 2]) / 2.1)
    tau = np.r_[0, np.cumsum(effort)]
    durations = np.clip(np.arange(-1, n + 2), 1, n - 1) * tau[-1] / n
    x = np.stack([np.interp(durations, tau, a) for a in p.T], axis=1)
    x[:3] = p[0]
    x[-3:] = p[-1]
    return x, tau[-1] / n


def jac(M, norm):
    # Row-wise product of a scalar basis and a pose covector.
    a = M.tocoo()
    cols = (3 * a.col[:, None] + np.arange(3)).ravel()
    return sp.csr_matrix(
        ((norm[a.row] * a.data[:, None]).ravel(), (a.row.repeat(3), cols)),
        shape=(M.shape[0], 3 * M.shape[1]),
    )


def deform(g, sc, p, n=110, repeat=40, samples=5, buffer=0.002):
    name, q, t0, _ = sc
    s = Solid(partition(name)[0], g, gate=1)
    x, h = seed(p, n)
    M, V, A = matrices(n, samples)
    # Acceleration is affine on each span, hence only knots are needed.
    A = A[::samples, :]
    N = x.size
    rows = []
    h0 = t0.sum() / n
    for epoch in range(repeat):
        # Use linear supports at current poses and a small box for the model.
        hits = s.query(M @ x, 0.18, 4)
        ii, jj = np.nonzero(hits[:, :, 0] < 0.18 - 1.0e-9)
        e = hits[ii, jj]
        E = len(e)
        mats = []
        b = []

        def lower(D, y, a=0.0, geometric=False):
            mats.append(
                sp.hstack(
                    (
                        D,
                        sp.csr_matrix(np.broadcast_to(a, (len(y),))[:, None]),
                        sp.eye(E) if geometric else sp.csr_matrix((len(y), E)),
                    )
                )
            )
            b.append(y)

        lower(jac(M[ii], e[:, [NX, NY, YAW]]), 0.09 + buffer - e[:, 0], geometric=True)
        for B, v, w, d in [(V, 1.25, 2.1, 1), (A, 1.55, 4.5, 2)]:
            speed = B @ x
            # Supporting planes are a relaxation. Only final interval checks count.
            xy = speed[:, :2]
            lengths = np.linalg.norm(xy, axis=1)
            tang = xy / np.maximum(lengths[:, None], 1.0e-10)
            for angle in (0.0, 0.45, -0.45):
                u = tang @ old.rot(angle)
                c = np.c_[u, np.zeros(len(u))]
                lower(
                    -jac(B, c), np.sum(xy * u, axis=1) - v * h**d, v * d * h ** (d - 1)
                )
            c = np.zeros_like(speed)
            c[:, 2] = 1.0
            H = jac(B, c)
            for sign in [-1.0, 1.0]:
                lower(-sign * H, sign * speed[:, 2] - w * h**d, w * d * h ** (d - 1))
        ben = sp.eye(N + 1 + E)
        scale = 0.12 if epoch < 12 else (0.045 if epoch < 24 else 0.016)
        radius = np.tile([scale, scale, scale * 2.0], len(x))
        radius[:9] = radius[-9:] = 0.0
        mat = sp.vstack(mats + [ben], format="csc")
        bl = np.r_[np.concatenate(b), -radius, -min(h * 0.5, h - 0.6 * h0), np.zeros(E)]
        bu = np.r_[np.full(sum(map(len, b)), np.inf), radius, np.inf * np.ones(E + 1)]
        # Mild trust regularization, positive slack penalty and a duration term.
        H = sp.diags(np.r_[np.full(N, 1.0 / n), 1.0, np.full(E, 10.0)], format="csc")
        f = np.r_[np.zeros(N), 1.0, np.full(E, 0.25)]
        opt = osqp.OSQP()
        opt.setup(
            P=H,
            q=f,
            A=mat,
            l=bl,
            u=bu,
            eps_abs=2.0e-5,
            eps_rel=1.0e-5,
            max_iter=4000,
            verbose=False,
        )
        res = opt.solve()
        if res.info.status_val not in (1, 2, 7):
            raise RuntimeError(res.info.status)
        delta = res.x[:N].reshape(x.shape)
        delta[:3] = delta[-3:] = 0.0
        inc = res.x[N]
        alpha = 0.75 if epoch < 20 else 0.6
        if not np.isfinite(inc) or np.max(abs(delta)) > 1.0:
            raise RuntimeError(res.info.status)
        x += alpha * delta
        h += alpha * inc
        c, t = power(x, h0)
        status, witness, meta, _ = s.check(c, t, depth=15)
        l = metrics(c, t)["dynamic"]
        der, info = limits(c, t)
        row = dict(
            length=metrics(c, t)["length"],
            sample=float(s.query(M @ x, 0.18, 1)[:, 0].min()),
            i=epoch,
            required=n * h,
            geometry=status,
            min_sample=meta[1],
            peak=l,
            limits=der.min(),
            qp=res.info.status,
            qp_it=res.info.iter,
            slacks=res.x[N + 1 :].sum(),
            cost=res.info.run_time,
            queries=s.counts()["pairs"],
        )
        rows.append(row)
        if epoch % 10 == 9 or epoch == repeat - 1:
            stream = io.BytesIO()
            np.savez_compressed(stream, x=x, h=h, seed_path=p, i=epoch)
            atomic(
                OUT / "splines" / f"last_{n}_{repeat}_{len(p)}.npz", stream.getvalue()
            )
        if epoch % 5 == 0:
            print(
                n,
                epoch,
                round(n * h, 3),
                status,
                round(meta[1], 5),
                round(l, 5),
                res.info.status,
                flush=True,
            )
        if status == 1 and np.min(der) == 1 and dynamic_ok(metrics(c, t)):
            c, t = restrict(c, t, t0)
            s1 = Solid(partition(name)[0], g, gate=1)
            if s1.check(c, t)[0] != 1 or np.min(limits(c, t)[0]) != 1:
                continue
            if not dynamic_ok(metrics(c, t)):
                continue
            outcome, bnd = audit(g, (name, q, t, None), c)
            if outcome == "ok" and threshold(g, partition(name)[0], c, t)[0] == "ok":
                row.update(status="certified", clearance=bnd["lower"])
                return rows, (c, t)
    return rows, None


def test():
    rng = np.random.default_rng(114701)
    records = []
    for n in [5, 7, 17, 50]:
        p = rng.uniform(-1, 1, (4, 3))
        x, h = seed(p, n)
        c, t = power(x, h)
        b = joints(c, t)
        pva = max(
            np.max(abs(b[0, -1] - bc0(p)[3:])),
            np.max(abs(b[1, 0] - bc0(p)[:3])),
            np.max(abs(b[0, :-1] - b[1, 1:])),
        )
        e = []
        for d, B in enumerate(matrices(n, 6)):
            t = np.arange(6) * h / 6
            v = np.arange(6)
            coeff = np.prod([v - i for i in range(d)], axis=0) if d else 1.0
            A = (coeff * t[:, None] ** np.maximum(0, v - d) @ c).reshape(-1, 3)
            q = rng.random((B.shape[0], 3))
            err = max(
                abs(A - B @ x / h**d).max(),
                abs(jac(B, q) @ x.ravel() - ((B @ x) * q).sum(1)).max(),
            )
            assert err < 1.0e-8 and pva < 1.0e-8
            records.append(dict(n=n, d=d, pva=pva, basis_error=err))
    write(OUT / "spline_tests.csv", records)


def run(n=110, k=40, sub=4):
    test()
    candidates = {
        r["uid"] for r in read(OUT / "within_summary.csv") if r["original"] == "0"
    }
    already = {r["uid"] for r in read(OUT / "overlap.csv") if r["status"] == "proved"}
    neg = {
        r["uid"] for r in read(OUT / "kin_bound_48_256.csv") if r["incompatible"] == "1"
    }
    pending = candidates - already - neg
    for job in old.spec():
        if not any(uid.startswith(f"{job[0]}.{job[1]}.") for uid in pending):
            continue
        g, data = load(job)
        for m, sc in data:
            uid = key(m)
            if uid not in pending:
                continue
            pth = OUT / "span" / f"{uid}_{sub}.npz"
            if not pth.exists():
                print("missing path", uid)
                continue
            p = np.load(pth)["path"]
            tic = now()
            rows, w = deform(g, sc, p, n, k)
            print(uid, n, k, w is not None, ms(tic))
            stem = OUT / "splines" / f"{uid}_{sub}_{n}_{k}"
            write(stem.with_suffix(stem.suffix + ".csv"), rows)
            if w:
                buf = io.BytesIO()
                np.savez_compressed(buf, c=w[0], t=w[1])
                atomic(stem.with_suffix(stem.suffix + ".npz"), buf.getvalue())


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
