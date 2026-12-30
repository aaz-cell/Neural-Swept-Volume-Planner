from core9 import *
from branch7 import fixed
from scipy.optimize import linprog


def capability(st):
    g, b, r, _ = st.lin
    t = now()
    m, n = g.shape
    lp = linprog(
        np.r_[np.zeros(n), 1],
        -np.c_[g, np.ones(m)],
        -b,
        bounds=list(zip(-r, r)) + [(0, None)],
        method="highs",
        options={"threads": 1},
    )
    assert lp.success
    lpms = elapsed(t)
    z = np.zeros(n)
    for j in range(24):
        i = np.argmax(b - g @ z)
        z = (z + 0.08 * g[i] / np.sqrt(j + 1)).clip(-r, r)
    approx = (b - g @ z).max(initial=0)
    qpz = correct(g, b, r, Counter())
    slack = (b - g @ qpz).max(initial=0)
    v = g / np.maximum(np.linalg.norm(g, axis=1)[:, None], 1e-8)
    low = (b - abs(g) @ r).max(initial=0)
    assert low - 2e-6 <= lp.fun <= min(approx, slack) + 2e-6
    return dict(
        lp=lp.fun,
        lpms=lpms,
        approx=approx,
        qp=slack,
        lower=low,
        opposite=(v @ v.T).min(initial=0),
        rank=np.linalg.matrix_rank(g),
    )


def diagnostic(job):
    sp, k = job
    sc, m = scene(sp, k, 70000)
    s = Counter()
    hist = [begin(sc, s)]
    a, _ = pick(hist[0], 7, s, 801)
    follow(hist, -1, a, s, 8)
    rows = []
    for h, (x, y) in enumerate(zip(hist, hist[1:])):
        if not len(x.a):
            continue
        p = progress(hist[: h + 2])
        old = fixed(sc, y.c, x.a)
        loss = lambda a: np.sum(np.maximum(0.09 - a, 0) ** 2)
        init = gate5(sc[0], x.c, *sc[2:])
        fin = gate5(sc[0], y.c, *sc[2:])
        dx = np.r_[x.a[:, 8], fixed(sc, x.c, y.a)]
        dy = np.r_[old, y.a[:, 8]]
        both = np.vstack([x.a, y.a])
        absolute = np.r_[0, np.cumsum(sc[2])][both[:, 22].astype(int)] + both[:, 7]
        _, index = np.unique(np.c_[both[:, 0], absolute], axis=0, return_index=True)
        dx, dy = dx[index], dy[index]
        common = danger(x.a) & danger(y.a)

        def worst(a, i):
            v = a[a[:, 0] == i]
            return v[v[:, 8].argmin()]

        pairs = [(worst(x.a, i), worst(y.a, i)) for i in common]
        row = dict(
            migration=max(
                (np.linalg.norm(u[9:11] - v[9:11]) for u, v in pairs), default=0
            ),
            peak_gain=max(0, 0.09 - x.a[:, 8].min()) - p["peak"],
            added_fraction=p["added"] / max(1, len(danger(y.a))),
            lost_fraction=p["gone"] / max(1, len(danger(x.a))),
            split=sp,
            id=k,
            h=h + 1,
            fixed_drop=vio(x.a) ** 2 - loss(old),
            union_drop=loss(dx) - loss(dy),
            lo=fin[:, 1].min(),
            hi=fin[:, 0].min(),
            prev=init[:, 0].min(),
            **p
        )
        if h in (1, 3):
            row.update(capability(x))
            row.update(
                {"wide_" + key: v for key, v in capability(block(x, True)).items()}
            )
        rows.append(row)
    return rows


def canon(sc):
    n, q, t, o = sc
    z = rot(q[0, 2])
    p = q[0, :2]
    v = np.round((o - p) @ z, 10)
    return (
        n,
        np.round(np.c_[(q[:, :2] - p) @ z, q[:, 2] - q[0, 2]], 10),
        t,
        v[np.lexsort((v[:, 1], v[:, 0]))],
    )


def compare(sc):
    s = Counter()
    st = begin(sc, s)
    score = infer(weights8(801), encode(*compact(st)))
    act = select(score)[0]
    end, w, _ = attempt(st, act, s)
    g, b, r, scale = st.lin
    z = np.zeros_like(r)
    for _ in range(40):
        z -= (z - 200 * g.T @ (b - g @ z).clip(0)) / (1 + 200 * np.sum(g * g))
        a = z.reshape(-1, 3)
        a[:, :2] /= np.maximum(1, np.linalg.norm(a[:, :2], axis=1) / r[::3])[:, None]
        a[:, 2] = a[:, 2].clip(-r[::3], r[::3])
    return st, score, act, w, end.c - st.c, z.reshape(-1, 3)


def equiv():
    rng = np.random.default_rng(888)
    rows = []
    for k in range(30):
        sc, _, _ = scene7("hard", k)
        n, q, t, o = sc
        x = begin(sc, Counter())
        a = rng.random(9)
        l, g, b, r, scale, R, H, u = system(x, a)
        rng.normal(size=len(r))
        rng.normal(size=len(r))
        rng.permutation(x.a)
        angle = rng.uniform(-5, 5)
        trans = rng.normal(size=2)
        T = rot(angle)
        alt = n, np.c_[q[:, :2] @ T.T + trans, q[:, 2] + angle], t, o @ T.T + trans
        for mode in ["raw", "canonical", "reverse", "translation"]:
            first, second = sc, alt
            if mode == "canonical":
                first, second = canon(sc), canon(alt)
            if mode == "reverse":
                second = n, q, t, o[::-1].copy()
            if mode == "translation":
                second = n, q + np.r_[trans, 0], t, o + trans
            st, p, i, w, d, z = compare(first)
            st2, p2, j, w2, e, z2 = compare(second)
            shift = step(st, a, Counter())[0] - st.c
            shift2 = step(st2, a, Counter())[0] - st2.c
            if mode == "raw":
                for arr in [d, z, shift]:
                    arr[..., :2] = arr[..., :2] @ T.T
            rows.append(
                dict(
                    id=k,
                    mode=mode,
                    contacts=len(st.a),
                    contacts2=len(st2.a),
                    score=abs(p - p2).max(),
                    same=int(i == j),
                    agree=int((w == "ok") == (w2 == "ok")),
                    world=abs(d - e).max(),
                    local=abs(shift - shift2).max(),
                    disk=np.linalg.norm(z - z2) if z.shape == z2.shape else np.nan,
                    range1=str(st.l.ranges),
                    range2=str(st2.l.ranges),
                )
            )
    write("equivariance", rows)


if __name__ == "__main__":
    equiv()
    write(
        "capacity",
        [
            r
            for rows in runbatch(
                "capacity_union", list(it.product(counts, range(12))), diagnostic
            )
            for r in rows
        ],
    )
