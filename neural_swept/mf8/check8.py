from scenes8 import *


def check():
    rng = np.random.default_rng(888)
    logs = []
    for k in range(30):
        sc, _, _ = scene7("hard", k)
        n, q, t, o = sc
        st = begin(sc, Counter())
        a = rng.random(9)
        l, g, b, r, scale, R, H, u = system(st, a)
        assert np.linalg.eigvalsh(H).min() > 0.099
        z = rng.normal(size=len(r)) * 0.05
        v = rng.normal(size=len(r))
        f = lambda z: obj(z, g, b, H, u)
        err = abs((f(z + 1e-6 * v)[0] - f(z - 1e-6 * v)[0]) / 2e-6 - f(z)[1] @ v)
        assert err < 1e-5, err
        d, _ = step(st, a, Counter())
        outside = np.ones(len(t), bool)
        for lo, hi, *_ in l.blocks:
            outside[lo:hi] = False
            for j0 in range(3):
                assert np.max(abs(basis(0.0, j0) @ (d - st.c)[lo])) < 1e-7
                assert np.max(abs(basis(t[hi - 1], j0) @ (d - st.c)[hi - 1])) < 1e-7
        assert np.array_equal(d[outside], st.c[outside])
        x, h = compact(st)
        w = weights8(801)
        pred = lambda X, H: infer(w, encode(X, H))
        assert np.max(abs(pred(x, h) - pred(rng.permutation(x), h))) < 1e-5
        angle = rng.uniform(-5, 5)
        trans = rng.normal(size=2)
        T = rot(angle)
        alt = n, np.c_[q[:, :2] @ T.T + trans, q[:, 2] + angle], t, o @ T.T + trans
        st2 = begin(alt, Counter())
        e, _ = step(st2, a, Counter())
        dc = d - st.c
        dc[:, :, :2] = dc[:, :, :2] @ T.T
        change = np.max(abs(dc - (e - st2.c)))
        pchange = np.max(abs(pred(x, h) - pred(*compact(st2))))
        gate = (
            lambda st, c: verify(
                st.__class__(st.sc, c, st.a), Gate(st, Counter(), 5), Counter()
            )
            == "ok"
        )
        jac = np.stack(
            [
                (step(st, a + v, Counter())[0] - step(st, a - v, Counter())[0])[
                    :, 0
                ].ravel()
                / 2e-4
                for v in np.eye(9) * 1e-4
            ]
        )
        sv = np.linalg.svd(g, compute_uv=False)
        leak = max(
            np.linalg.norm(g @ project(g, v, mode))
            for mode in ["svd", "qr", "implicit"]
        )
        logs.append(
            dict(
                k=k,
                fd=err,
                shift=change,
                net=pchange,
                agree=int(gate(st, d) == gate(st2, e)),
                m=len(g),
                n=len(r),
                rank=np.linalg.matrix_rank(g),
                param_rank=np.linalg.matrix_rank(jac, tol=1e-3),
                leak=leak,
                spectrum=json.dumps(sv.tolist()),
            )
        )
    write("tests", logs)
    for a in [np.eye(3), np.zeros((0, 3)), np.ones((4, 3)), np.diag([1, 1e-14, 0])]:
        for mode in ["svd", "qr", "implicit"]:
            assert np.linalg.norm(a @ project(a, np.ones(3), mode)) < 1e-8
    print(
        "passed",
        len(logs),
        max(r["fd"] for r in logs),
        max(r["shift"] for r in logs),
        max(r["net"] for r in logs),
        sum(r["agree"] for r in logs),
    )


def drive():
    rows = []
    for reverse, early, offset in it.product(
        [0, 1], [0.35, 0.65], [0, 0.4, 0.8, 1.2, -1.2]
    ):
        x = 3.6 * early
        a = np.arctan2(offset, x)
        b = np.arctan2(-offset, 3.6 - x)
        q = np.array(
            [
                [-1.8, 0, 0],
                [-1.8, 0, a],
                [x - 1.8, offset, a],
                [x - 1.8, offset, b],
                [1.8, 0, b],
                [1.8, 0, 0],
            ]
        )
        q[:, 2] += reverse * np.pi
        t = np.full(5, 4.5)
        c = np.zeros((5, 6, 3))
        c[:, 0] = q[:-1]
        c[:, 3:] = (
            np.diff(q, axis=0)[:, None]
            * np.array([10, -15, 6])[None, :, None]
            / t[:, None, None] ** np.arange(3, 6)[None, :, None]
        )
        m = evaluate5(("L", q, t, np.array([[0.0, 0.0]])), c, Counter())
        assert m["lateral"] < 1e-9
        rows.append(
            dict(**m, why=reason(m), reverse=reverse, turn=early, offset=offset)
        )
    write("drive", rows)


if __name__ == "__main__":
    check()
    drive()
