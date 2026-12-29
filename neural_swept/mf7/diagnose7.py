"""Offline counterfactual checks. Recompute on the old interval using shifted coefficients."""

from gate7 import *


def restrict(c, l):
    return np.stack(
        [
            sum(comb(j, k) * c[j] * l[:, None] ** (j - k) for j in range(k, 6))
            for k in range(6)
        ],
        1,
    )


def closest(P, q):
    w = np.roll(P, -1, axis=0) - P
    x = q[:, None] - P
    z = (
        x
        - w
        * ((x * w).sum(2) / np.maximum((w * w).sum(1), 1e-18)).clip(0, 1)[:, :, None]
    )
    return (z * z).sum(2).argmin(1)


def detail(st, k, nxt, last):
    n, q, t, o = st.sc
    a = st.a
    d = nxt.c
    seg = a[:, 22].astype(int)
    ids = a[:, 0].astype(int)
    dc, lin = descriptor(st, d)
    z = labels(st, nxt)
    win = np.empty(len(a))
    tau = np.empty(len(a))
    dom = np.empty(len(a))
    for j in np.unique(ids):
        ind = np.where(ids == j)[0]
        l = a[ind, 2]
        h = a[ind, 3]
        c = restrict(d[seg[ind]].transpose(1, 0, 2), l)
        y = gate5(n, c, h - l, o[j : j + 1])
        win[ind] = y[:, 0]
        tau[ind] = y[:, 2] + l
        dom[ind] = gate5(n, d, t, o[j : j + 1])[:, 0].argmin()
    p = at(st.c, a)
    b = a.copy()
    b[:, 7] = tau
    p2 = at(d, b)
    local = lambda x: (rot(-x[:, 2]) @ (o[ids] - x[:, :2])[:, :, None])[:, :, 0]
    poly = partition(n)[0]
    switch = closest(poly, local(p)) != closest(poly, local(p2))
    g, h, r, _ = st.lin
    v = nxt.c - st.c
    mag = np.linalg.norm(v[:, 0, :2], axis=1).max()
    angle = abs(v[:, 0, 2]).max()
    norm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
    cos = norm @ norm.T
    m = dict(
        k=k,
        contacts=len(a),
        segments=len(t),
        supports=len(st.l.ids),
        max_err=abs(win - lin).max(),
        mae=abs(win - lin).mean(),
        fixed=abs(z[:, 0] - lin).mean(),
        drift=abs(win - z[:, 0]).mean(),
        dominance=abs(z[:, 2] - win).mean(),
        min_switch=(dom != seg).mean(),
        time_shift=abs(tau - a[:, 7]).mean(),
        edge_switch=switch.mean(),
        predicted=vio(a) - np.linalg.norm((0.09 - lin).clip(0)),
        actual=vio(a) - vio(nxt.a),
        added=len(danger(nxt.a) - danger(a)),
        lost=len(danger(a) - danger(nxt.a)),
        translation=mag,
        yaw=angle,
        conflict=cos.min(),
        insufficient=int(np.any(abs(g) @ r < h)),
        overshoot=int(vio(a) < vio(nxt.a)),
        oscillation=int(
            last is not None
            and np.vdot(last[:, 0], v[:, 0])
            < -0.5 * np.linalg.norm(last[:, 0]) * np.linalg.norm(v[:, 0])
        ),
    )
    return m, np.c_[lin, z[:, 0], win, z[:, 2], dc[:, 2], tau - a[:, 7], switch]


def diagnostic(job):
    split, i = job
    sc, m, _ = scene7(split, i)
    st = begin(sc, Counter())
    rows = []
    points = []
    for j in [0, 1, 12]:
        s = Counter()
        tr = []
        end, w, _ = rollout(st, [j], Gate(st, s, 5), s, trace=tr)
        last = None
        for it, (cur, k, nxt) in enumerate(tr):
            r, z = detail(cur, k, nxt, last)
            last = nxt.c - cur.c
            rows.append(dict(**m, **r, first=j, step=it, reason=w))
            if j == 0:
                points.extend(
                    dict(
                        seed=m["seed"],
                        step=it,
                        **dict(
                            zip(
                                "lin fixed interval allmin yaw drift changed".split(), v
                            )
                        )
                    )
                    for v in z
                )
    return rows, points


def check():
    from actions import sequential

    for i in range(30):
        sc, m, ref = scene7("smoke", i)
        st = begin(sc, Counter())
        n, q, t, o = sc
        assert reason(evaluate5(sc, ref, Counter())) == "ok"
        assert np.allclose(
            st.move(0, Counter())[0],
            st.l.add(st.c, sequential(sc, st.l, st.a, Counter())),
        )
        for j in range(A):
            d, l = st.move(j, Counter())
            outside = np.ones(len(t), bool)
            for a, b, *_ in l.blocks:
                outside[a:b] = False
            assert np.array_equal(d[outside], st.c[outside])
            assert stats4(d, t, np.ones((len(t), 5)))["join"] < 1e-7
            for u in [0, 1, 2]:
                assert abs(basis(t[-1], u) @ (d[-1] - st.c[-1])).max() < 1e-7
                assert abs(basis(0.0, u) @ (d[0] - st.c[0])).max() < 1e-7
        # Independent GEOS / signed polygon distance at the original critical times.
        p = at(st.c, st.a)
        pts = sh.points(
            (rot(-p[:, 2]) @ (o[st.a[:, 0].astype(int)] - p[:, :2])[:, :, None])[
                :, :, 0
            ]
        )
        poly = sh.Polygon(partition(n)[0])
        sdf = sh.distance(poly.boundary, pts) * np.where(
            sh.contains(poly, pts), -1.0, 1.0
        )
        assert abs(sdf - fixed(sc, st.c, st.a)).max() < 1e-7
        for k in range(2, 8):
            s = Counter()
            gate = Gate(st, s, k)
            for c in [ref, st.c, ref]:
                v = gate.verify(c)
                assert (v[:, 1].min() >= 0.09) == (
                    reason(evaluate5(sc, c, Counter())) == "ok"
                )
    print("PASS 360 branch splices, 30 GEOS event sets, 540 gate sequences")


def diffdrive():
    rows = []
    for side in [-1, 1]:
        for y in [0, 0.5, 1, 1.5]:
            angle = side * np.arctan(y / 1.7)
            q = np.array(
                [
                    [-1.7, 0, 0],
                    [-1.7, 0, angle],
                    [0, side * y, angle],
                    [0, side * y, -angle],
                    [1.7, 0, -angle],
                    [1.7, 0, 0],
                ]
            )
            t = np.full(5, 4.0)
            c = np.zeros((5, 6, 3))
            c[:, 0] = q[:-1]
            c[:, 3:] = (
                np.diff(q, axis=0)[:, None]
                * np.array([10 / 4**3, -15 / 4**4, 6 / 4**5])[None, :, None]
            )
            sc = ("rect", q, t, np.array([[0.0, 0.0]]))
            m = evaluate5(sc, c, Counter())
            assert m["lateral"] < 1e-10
            rows.append(dict(**m, side=side, offset=y, reason=reason(m)))
    save("drive", rows)


if __name__ == "__main__":
    check()
    diffdrive()
    rows = batch(
        "diagnosis",
        [(sp, i) for sp in ["ID", "hard"] for i in range(int(sys.argv[1]))],
        diagnostic,
    )
    for j, tag in enumerate(["diagnosis", "contact"]):
        save(tag, [r for a in rows for r in a[j]])
