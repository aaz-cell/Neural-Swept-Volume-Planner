from tasks import *
from scipy.optimize import linprog


def initial(scene, s):
    name, q, t, o = scene
    c = spline(t, bc0(q), q[1:-1], False)[0]
    a = events(name, c, t, o, 10, s)
    return c, a


def windows(a, t, w):
    n = len(t)
    if w == 9:
        return [[0, n]]
    bad = a[a[:, 8] < 0.09]
    if not len(bad):
        return [[0, min(2, n)]]
    if w == 7:
        g = jacobian(bad, response(tuple(t))).reshape(len(bad), -1, 3)
        r = np.linalg.norm(g, axis=2)
        j = np.where((r >= 0.12 * r.max(1, keepdims=True)).any(0))[0]
        return spans([(int(k), int(k + 2)) for k in j])
    if w == 8:
        u = bad[:, 13:15]
        w = 4 if np.linalg.norm(u.mean(0)) < 0.65 else 1
    left, right = [(0, 0), (1, 1), (2, 2), (3, 3), (5, 5), (4, 1), (1, 4)][w]
    return spans(
        [
            (max(l - left, 0), min(h + right, n))
            for l, h in map(lambda k: around(k, t), bad)
        ]
    )


class Lift:
    def __init__(self, t, ranges, dense=False):
        self.ranges = ranges
        self.blocks = []
        ids = []
        for l, h in ranges:
            j = len(ids)
            ids += list(range(l + 1, h))
            self.blocks.append((l, h, slice(j, len(ids)), response(tuple(t[l:h]))))
        self.ids = np.array(ids)
        self.mat = None
        if dense:
            self.mat = np.zeros((len(t), 6, len(ids)))
            for l, h, j, J in self.blocks:
                self.mat[l:h, :, j] = J

    def add(self, c, x):
        if self.mat is not None:
            return c + self.mat @ x
        z = c.copy()
        for l, h, j, J in self.blocks:
            z[l:h] += J @ x[j]
        return z

    def grad(self, a):
        if self.mat is not None:
            return jacobian(a, self.mat)
        G = np.zeros((len(a), len(self.ids), 3))
        for l, h, j, J in self.blocks:
            ii = (a[:, 22] >= l) & (a[:, 22] < h)
            if ii.any():
                b = a[ii].copy()
                b[:, 22] -= l
                G[ii, j] = jacobian(b, J).reshape(len(b), h - l - 1, 3)
        return G.reshape(len(a), 3 * len(self.ids))


def correct(G, b, r, s):
    # Eliminated squared slack with a dimensionless box and identity Hessian.
    def fun(x):
        h = np.maximum(b - G @ x, 0)
        return 0.5 * x @ x + 100 * h @ h, x - 200 * h @ G

    res = minimize(
        fun,
        np.zeros(len(r)),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-r, r)),
        options=dict(maxiter=20),
    )
    s["evals"] += res.nfev
    s["iters"] += res.nit
    s["lines"] += int(res.status == 2)
    return res.x


def linear(a, lift, t, radius, s):
    start = clock()
    G = lift.grad(a)
    ix = merge(a, G, t)
    scale = np.tile([1, 1, radius], len(lift.ids))
    G = G[ix] / scale
    b = 0.096 - a[ix, 8]
    r = np.repeat(
        np.minimum(0.16, 0.055 * np.minimum(t[lift.ids - 1], t[lift.ids]) ** 2), 3
    )
    s["jac_ms"] += (clock() - start) * 1000
    return G, b, r, scale


def seed5(k, scene, lift, lin, s):
    name, q, t, o = scene
    ids = lift.ids
    G, b, r, scale = lin
    z = np.zeros((len(ids), 3))
    if k == "zero" or not len(b):
        return z
    if k == "qp":
        x = correct(G, b, r, s)
    elif k == "grad":
        x = G.T @ b.clip(0)
        x *= 0.10 / max(abs(x).max(), 1e-8)
    elif k == "row":
        x = ((b.clip(0) / np.maximum((G * G).sum(1), 0.01))[:, None] * G).sum(0)
    elif k == "norm":
        x = np.linalg.lstsq(G, b.clip(0), rcond=0.02)[0]
    elif k == "history":
        bank = np.load(O / "bank.npz")
        target = np.array([b.max(), len(b) / 10, len(ids) / 10])
        u = bank["y"][np.linalg.norm(bank["x"] - target, axis=1).argmin()]
        z = np.stack(
            [
                np.interp(np.linspace(0, 1, len(ids)), np.linspace(0, 1, len(u)), v)
                for v in u.T
            ],
            1,
        )
        z[:, :2] = (rot(q[ids, 2]) @ z[:, :2, None])[:, :, 0]
        return z
    else:
        if k in ["left", "right"]:
            z[:, :2] = rot(q[ids, 2])[:, :, 1] * (0.11 if k == "left" else -0.11)
        elif k in ["cw", "ccw"]:
            z[:, 2] = 0.18 if k == "cw" else -0.18
        else:
            u = np.random.default_rng(int(k[-1])).normal(size=z.shape) * 0.09
            z = (2 * u + np.roll(u, 1, 0) + np.roll(u, -1, 0)) / 4
        return z
    return (x.clip(-r, r) / scale).reshape(-1, 3)


def evaluate5(scene, c, s, delta=0.09):
    name, q, t, o = scene
    tic = clock()
    v = gate5(name, c, t, o, delta)
    m = stats4(c, t, v)
    s["verify_ms"] += 1000 * (clock() - tic)
    s["verify_calls"] += v[:, 4].sum()
    return m


SKIP_WITNESSED = False


def project(scene, c, a, lift, s, seed="zero", x=None, steps=3, guard=False):
    name, q, t, o = scene
    radius = np.linalg.norm(partition(name)[0], axis=1).max()
    tic = clock()
    lin = linear(a, lift, t, radius, s)
    if x is None:
        x = seed5(seed, scene, lift, lin, s)
    G, b, r, scale = lin
    x = x.clip((-r / scale).reshape(-1, 3), (r / scale).reshape(-1, 3))
    z = lift.add(c, x)
    s["warm_ms"] += 1000 * (clock() - tic)
    if np.any(x):
        tick = clock()
        new = events(name, z, t, o, 10, s)
        if guard and (
            (np.maximum(0.09 - new[:, 8], 0) ** 2).sum()
            > (np.maximum(0.09 - a[:, 8], 0) ** 2).sum() + 1e-9
            or stats4(z, t, np.ones((len(t), 5)))["dynamic"] > 1.000001
        ):
            z = c
            x = np.zeros_like(x)
            s["rejected"] += 1
        else:
            a = new
            lin = linear(a, lift, t, radius, s)
        s["guard_ms"] += 1000 * (clock() - tick)
    trace = []
    best = None
    for it in range(steps + 1):
        if (it or np.any(x) or not len(a) or a[:, 8].min() >= 0.09) and not (
            SKIP_WITNESSED and it < steps and len(a) and a[:, 8].min() < 0.09
        ):
            m = evaluate5(scene, z, s)
            why = reason(m)
            trace.append([m["lower"], m["dynamic"], m["jerk"]])
            key = (why == "ok", m["dynamic"] <= 1.000001, m["lower"])
            if best is None or key > best[0]:
                best = (key, m, z, x)
            if why == "ok" or it == steps or not len(a):
                break
        if it:
            lin = linear(a, lift, t, radius, s)
        G, b, r, scale = lin
        start = clock()
        dx = (correct(G, b, r, s) / scale).reshape(-1, 3)
        s["solve_ms"] += 1000 * (clock() - start)
        s["steps"] += 1
        x = x + dx
        z = lift.add(c, x)
        a = events(name, z, t, o, 10, s)
    _, m, z, x = best
    return m, z, x, trace


def metrics(m, s, tic):
    ms = 1000 * (clock() - tic)
    why = reason(m) if ms <= 3000 else "timeout"
    return dict(
        **m,
        ms=ms,
        success=int(why == "ok"),
        reason=why,
        queries=s["sdf"] + s["verify_calls"],
        **{
            k: s[k]
            for k in "evals iters lines steps verify_ms verify_calls screen_ms search_ms jac_ms warm_ms guard_ms solve_ms rejected features5_ms network_ms graph_ms selection_ms repair_ms".split()
        }
    )
