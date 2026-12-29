from data7 import *

PILOT_V1 = os.getenv("MF7_PILOT_V1", "0") == "1"
A = 12


def vio(a):
    return np.linalg.norm((0.09 - a[:, 8]).clip(0))


def danger(a):
    return set(a[a[:, 8] < 0.09, 0].astype(int))


def at(c, a, j=0):
    return (basis(a[:, 7], j)[:, None, :] @ c[a[:, 22].astype(int)])[:, 0]


def fixed(sc, c, a):
    n, q, t, o = sc
    return np.array(
        [
            native.witness6(world(n), c[int(v[22])], t[int(v[22])], v[7], o[int(v[0])])
            for v in a
        ]
    )


def conflict(a):
    return len(a) > 1 and np.linalg.norm(a[:, 11:13].mean(0)) < 0.65


class State:
    def __init__(self, sc, c, a, lift=None, hist=(0, 0, 0, 0)):
        self.sc = sc
        self.c = c
        self.a = a
        self.hist = hist
        n, q, t, o = sc
        self.R = np.linalg.norm(partition(n)[0], axis=1).max()
        self.l = lift or Lift(t, windows(a, t, 1))
        self.lin = linear(a, self.l, t, self.R, Counter())

    def move(self, k, s):
        start = now()
        n, q, t, o = self.sc
        c = self.c
        a = self.a
        l = self.l
        G, b, r, scale = self.lin
        if k == 8:
            w = 4 if conflict(a) or (abs(G) @ r < b).any() else 3
            l = Lift(t, windows(a, t, w))
            G, b, r, scale = linear(a, l, t, self.R, s)
        if k == -1:
            z = correct(G, b, r, s)
        elif k == 1:
            z = G.T @ (b.clip(0) / np.maximum((G * G).sum(1), 0.01))
        elif k == 12:
            z = recover(G, pg(G, b, r, analytic(G, b), 10)[0], r)
        else:
            w = np.ones_like(r)
            z = np.zeros_like(r)
            order = np.argsort(-b)
            if k == 2:
                w[2::3] = 0.015
            if k == 3:
                w.reshape(-1, 3)[:, :2] = 0.025
            if k in [4, 5, 6, 7]:
                i = a[:, 8].argmin()
                j = int(a[i, 22])
                u = l.ids - j - a[i, 7] / t[j]
                if k in [4, 5]:
                    v = c[l.ids, 1, :2]
                    speed = np.linalg.norm(v, axis=1)
                    tan = v / np.maximum(0.01, speed[:, None])
                    tan[speed < 0.01] = rot(c[l.ids[speed < 0.01], 0, 2])[:, :, 0]
                    z.reshape(-1, 3)[:, :2] = (
                        (0.15 if k == 4 else -0.15)
                        * np.exp(-0.24 * u * u)[:, None]
                        * np.c_[-tan[:, 1], tan[:, 0]]
                    )
                else:
                    sign = 1 if k == 6 else -1
                    profile = np.exp(-0.52 * (u + 0.78 * sign) ** 2)
                    omega = c[l.ids, 1, 2]
                    z[2::3] = sign * 0.14 * profile * np.where(omega < 0, -1, 1)
                    w[2::3] = 0.05 + 3 * profile
            if k == 9:
                r = (0.25 if not PILOT_V1 and conflict(a) else 0.5) * r
            if k == 10:
                i = order[0]
                similarity = G @ G[i]
                order = np.lexsort((-b, similarity >= 0))
            bias = z.copy()
            den = (G**2 @ w) + 0.0001
            for _ in range(2):
                for j in order:
                    h = b[j] - G[j] @ z
                    if h > 0:
                        z = (z + h / den[j] * G[j] * w).clip(-r, r)
            if not PILOT_V1 and k in [4, 5, 6, 7]:
                z = 0.45 * z + 0.95 * bias
            if k == 8 and not PILOT_V1:
                # Relax high frequency distortion using only current knots.
                ids = l.ids
                knots = np.vstack([c[:, 0], q[-1]])
                smooth = (
                    0.5 * (knots[ids - 1] + knots[ids + 1]) - knots[ids]
                ).ravel() * scale
                z = 0.35 * z + 1.3 * smooth
            if k == 11:
                zs = [z, z * 0.5, z * 0.25]
                trials = [l.add(c, (v / scale).reshape(-1, 3)) for v in zs]
                z = zs[
                    np.argmin(
                        [
                            np.linalg.norm((0.09 - fixed(self.sc, d, a)).clip(0))
                            for d in trials
                        ]
                    )
                ]
                s["extra"] += 3 * len(a)
        d = l.add(c, (z.clip(-r, r) / scale).reshape(-1, 3))
        s["generate"] += elapsed(start)
        return d, l


def descriptor(st, d):
    a = st.a
    dc = at(d - st.c, a)
    lin = a[:, 8] + (dc * a[:, 13:16]).sum(1)
    return dc, lin


def features7(st, budget=35):
    n, q, t, o = st.sc
    a = st.a
    G, b, r, _ = st.lin
    if not len(a):
        return np.zeros((1, 26)), np.zeros(14)
    p = at(st.c, a)
    v = at(st.c, a, 1)
    acc = at(st.c, a, 2)
    local = lambda x: (rot(-p[:, 2]) @ x[:, :, None])[:, :, 0]
    speed = np.linalg.norm(v[:, :2], axis=1)
    curv = (v[:, 0] * acc[:, 1] - v[:, 1] * acc[:, 0]) / np.maximum(0.08, speed) ** 3
    g = st.l.grad(a) / np.tile([1, 1, st.R], len(st.l.ids))
    norm = np.linalg.norm(g, axis=1)
    u = g / np.maximum(norm[:, None], 1e-8)
    rel = (o[None] - p[:, None, :2]) @ rot(p[:, 2])
    z = np.linalg.norm(rel, axis=2)
    z[np.arange(len(a)), a[:, 0].astype(int)] = 5
    near = np.stack(
        [
            np.min(np.where(s * rel[:, :, j] > 0, z, 5), axis=1)
            for j in [0, 1]
            for s in [1, -1]
        ],
        1,
    )
    k = a[:, 22].astype(int)
    X = np.c_[
        a[:, 8],
        0.09 - a[:, 8],
        a[:, 7] / t[k],
        k / len(t),
        local(a[:, 9:11] - p[:, :2]),
        local(a[:, 11:13]),
        a[:, 15],
        norm,
        u @ u.mean(0),
        abs(g) @ r,
        speed,
        v[:, 2],
        curv.clip(-5, 5),
        near,
        local(v[:, :2]),
        p[:, 2] * 0 + st.R,
        abs(g.reshape(len(g), -1, 3)).sum(1),
        t[k],
    ]
    aux = np.r_[
        np.ptp(partition(n)[0], axis=0),
        len(a),
        len(st.l.ids),
        r.max(),
        len(t),
        len(o),
        vio(a),
        float(conflict(a)),
        st.hist,
        budget / 35,
    ]
    return X, aux


def advance(st, d, l, s, feedback=False):
    tic = now()
    a = events(st.sc[0], d, *st.sc[2:], 10, s)
    s["events"] += elapsed(tic)
    s["eval"] += 1
    h = (0, 0, 0, 0)
    if feedback:
        old = st.a
        diff = danger(a) - danger(old)
        gone = danger(old) - danger(a)
        h = (
            vio(old) - vio(a),
            len(diff),
            len(gone),
            float(abs(descriptor(st, d)[1].min() - a[:, 8].min(initial=0.108))),
        )
    return State(st.sc, d, a, l, h)


def begin(sc, s):
    tic = now()
    c, a = initial(sc, s)
    s["events"] += elapsed(tic)
    s["eval"] += 1
    return State(sc, c, a)


def verify(st, gate, s):
    tic = now()
    v = gate.verify(st.c)
    s["calls"] += v[:, 4].sum()
    m = stats4(st.c, st.sc[2], v)
    s["verify"] += elapsed(tic)
    return reason(m)


def rollout(st, plan, gate, s, steps=4, deadline=np.inf, trace=None):
    initial_v = vio(st.a)
    firstnew = 0
    why = "below90"
    for j in range(steps + 1):
        if now() > deadline:
            return st, "timeout", firstnew
        if not len(st.a) or st.a[:, 8].min() >= 0.09 or j == steps:
            why = verify(st, gate, s)
            if why == "ok" or not len(st.a) or j == steps:
                break
        k = plan[j] if j < len(plan) else -1
        d, l = st.move(k, s)
        nxt = advance(st, d, l, s)
        if not j:
            firstnew = len(danger(nxt.a) - danger(st.a))
        if trace is not None:
            trace.append((st, k, nxt))
        st = nxt
    return st, why, firstnew


def residual(st, d):
    dc, lin = descriptor(st, d)
    a = st.a
    p = at(st.c, a)
    o = st.sc[-1][a[:, 0].astype(int)]
    # second-order rigid rotation, nearest supporting line held fixed
    second = (
        lin
        + dc[:, 2] * (dc[:, 0] * a[:, 12] - dc[:, 1] * a[:, 11])
        - 0.5 * dc[:, 2] ** 2 * ((o - p[:, :2]) * a[:, 11:13]).sum(1)
    )
    return np.c_[dc, lin, second]


def labels(st, nxt):
    n, q, t, o = st.sc
    a = st.a
    d = nxt.c
    exact0 = fixed(st.sc, d, a)
    byobs = {int(i): gate5(n, d, t, o[int(i) : int(i) + 1]) for i in np.unique(a[:, 0])}
    seg = np.array([byobs[int(e[0])][int(e[22]), 0] for e in a])
    allmin = np.array([byobs[int(e[0])][:, 0].min() for e in a])
    return np.c_[exact0, seg, allmin]
