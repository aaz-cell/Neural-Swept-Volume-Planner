"""Fixed-duration piecewise quintics. All derivatives use physical segment time."""

from data4 import *

ev = ct.CDLL(str(R4 / "events.so"))
reader = ct.CDLL(str(R4 / "search.so"))
reader.weights4.argtypes = [ct.c_char_p]
reader.weights4.restype = ptr
net4 = reader.weights4(bytes(M4 / "B.txt"))
assert net4
netE = reader.weights4(bytes(M4 / "E.txt"))
assert netE
ev.events4.argtypes = [
    ptr,
    ptr,
    arr,
    ct.c_double,
    ct.c_int,
    arr,
    ct.c_int,
    arr,
    arr,
    ptr,
]
ev.events4.restype = ct.c_int
ev.gate4.argtypes = [ptr, ct.c_int, arr, arr, ct.c_int, arr, arr]
ev.gate4.restype = None
meters4 = "coarse temporal regional retained logs screen_ms features_ms net_ms search_ms sdf iterations fallback windows grad_ms".split()


def events(name, c, t, o, method, stat=None, log=False):
    if method not in [-2, -1, 0, 3, 8, 10, 12]:
        raise ValueError(method)
    if stat is None:
        stat = Counter()
    assert c.shape == (len(t), 6, 3) and o.shape == (len(o), 2)
    rows = []
    logs = []
    s = np.zeros(14)
    buf = np.empty((16 * len(o), 22))
    for i, h in enumerate(t):
        detail = np.empty((128 * len(o), 7)) if log else None
        s[4] = 0
        n = ev.events4(
            world(name),
            netE if method == 12 else net4,
            c[i],
            h,
            len(o),
            o,
            method,
            buf,
            s,
            None if not log else detail.ctypes.data,
        )
        if n:
            rows.append(np.column_stack((buf[:n], np.full(n, i))))
        if log and int(s[4]) > 0:
            logs.append(np.column_stack((detail[: int(s[4])], np.full(int(s[4]), i))))
    stat.update(dict(zip(meters4, s)))
    stat["pairs"] += len(o) * len(t)
    a = np.concatenate(rows) if rows else np.empty((0, 23))
    if log:
        return a, np.concatenate(logs) if logs else np.empty((0, 8))
    return a


def gate(name, c, t, o):
    assert (
        c.shape == (len(t), 6, 3)
        and o.shape == (len(o), 2)
        and np.isfinite(c).all()
        and (t > 0).all()
    )
    a = np.empty((len(t), 5))
    ev.gate4(world(name), len(t), c, t, len(o), o, a)
    return a


def basis(t, d=0):
    k = np.arange(6)
    return np.asarray(t)[..., None] ** np.maximum(k - d, 0) * np.prod(
        [k - j for j in range(d)], axis=0
    )


def pva(c, t):
    return np.stack([basis(t, j) @ c for j in range(3)])


def bc0(q):
    b = np.zeros((6, 3))
    b[[0, 3]] = q[[0, -1]]
    return b


def joints(c, t):
    return np.stack(
        [
            np.stack([basis(t, j)[:, None, :] @ c for j in range(3)], 1)[:, :, 0],
            c[:, :3] * np.array([1.0, 1.0, 2.0])[None, :, None],
        ],
        0,
    )


def stats4(c, t, v):
    b = joints(c, t)
    err = np.max(abs(b[0, :-1] - b[1, 1:]), initial=0)
    x = t[:, None] * np.linspace(0, 1, 65)
    p, u, a = [basis(x, i) @ c for i in range(3)]
    speed, acc = [np.linalg.norm(z[:, :, :2], axis=2).max() for z in [u, a]]
    omega, alpha = [np.abs(z[:, :, 2]).max() for z in [u, a]]
    dyn = max(speed / 1.25, acc / 1.55, omega / 2.1, alpha / 4.5)
    lateral = np.abs(
        np.cos(p[:, :, 2]) * u[:, :, 1] - np.sin(p[:, :, 2]) * u[:, :, 0]
    ).max()
    jerk = jerk_matrix(t)
    return dict(
        clearance=v[:, 0].min(),
        lower=v[:, 1].min(),
        length=np.linalg.norm(np.diff(p[:, :, :2], axis=1), axis=2).sum(),
        duration=t.sum(),
        jerk=np.sum(c * (jerk @ c)),
        speed=speed,
        acc=acc,
        omega=omega,
        alpha=alpha,
        dynamic=dyn,
        lateral=lateral,
        join=err,
    )


def jerk_matrix(t):
    k = np.arange(6)
    fac = k * (k - 1) * (k - 2)
    n = np.maximum(1, np.add.outer(k, k) - 5)
    return np.outer(fac, fac) * t[:, None, None] ** n / n


def jacobian(a, J):
    if not len(a):
        return np.empty((0, J.shape[2] * 3))
    k = a[:, 22].astype(int)
    H = (basis(a[:, 7])[:, None, :] @ J[k])[:, 0]
    return (H[:, :, None] * a[:, None, 13:16]).reshape(len(a), -1)


def merge(a, G, t):
    if len(a) < 2:
        return np.arange(len(a))
    ts = a[:, 7] + np.r_[0, t.cumsum()][a[:, 22].astype(int)]
    # Only merge coincident endpoints, using the stronger contact.
    prev = {}
    keep = []
    for i in np.argsort(ts, kind="stable"):
        key = a[i, 0]
        j = prev.get(key)
        if (
            j is not None
            and ts[i] - ts[j] < 1e-7
            and np.linalg.norm(a[i, 9:11] - a[j, 9:11]) < 1e-7
            and a[i, 11:13] @ a[j, 11:13] > 0.999
            and G[i] @ G[j]
            >= 0.999 * np.linalg.norm(G[i]) * np.linalg.norm(G[j]) - 1e-12
        ):
            continue
        prev[key] = i
        keep.append(i)
    return np.array(keep)


def select(a, G, t, mode, radius):
    n = len(t) - 1
    if mode == 0 or not len(a):
        return np.arange(n), 1.0, np.ones(n)
    J = G.reshape(len(a), n, 3) / np.array([1, 1, radius])
    strengths = np.linalg.norm(J, axis=2)
    h = np.maximum(0.001, 0.09 - a[:, 8])
    score = np.linalg.norm(strengths * h[:, None], axis=0)
    if mode == 1:
        knots = t.cumsum()[:-1]
        closest = abs(
            knots[None, :]
            - (np.r_[0, t.cumsum()][a[:, 22].astype(int)] + a[:, 7])[:, None]
        ).argmin(1)
        score = np.bincount(closest, minlength=n).astype(float)
    if mode == 2:
        score = strengths.max(0)
    if mode == 5:
        score *= np.minimum(t[:-1], t[1:]) ** 2
    if mode == 6:
        # Linearized row-by-row repair capacity in a scaled infinity box.
        need = h.copy()
        cap = 0.08 * np.abs(J).sum(2)
        ids = []
        for _ in range(n):
            gain = np.minimum(need[:, None], cap).sum(0)
            gain[ids] = -1
            j = int(gain.argmax())
            ids.append(j)
            need = (need - cap[:, j]).clip(0)
            if need.max() < 1e-6:
                break
    else:
        rank = np.argsort(-score)
        size = (
            1
            if mode in [2, 3, 5]
            else (
                np.count_nonzero(score)
                if mode == 1
                else 1 + np.sum(np.cumsum(score**2) < 0.95 * (score**2).sum())
            )
        )
        ids = rank[: max(1, size)]
    return np.sort(ids), np.sum(score[ids] ** 2) / max(1e-15, score @ score), score


class Block:
    def __init__(self, name, c, t, o, qref, method, stat):
        self.name = name
        self.t = t
        self.o = o
        self.stat = stat
        self.method = method
        self.ref = qref
        tic = perf_counter()
        self.bc = np.vstack([pva(c[0], 0), pva(c[-1], t[-1])])
        self.q = c[1:, 0].copy()
        self.c, self.J, _ = spline(t, self.bc, self.q)
        self.K = jerk_matrix(t)
        self.D = [basis(t[:, None] * np.linspace(0, 1, 7), i) for i in [1, 2]]
        self.H = 1.1 * np.eye(len(t) - 1) + 0.0003 * (
            self.J.reshape(-1, len(t) - 1).T @ (self.K @ self.J).reshape(-1, len(t) - 1)
        )
        stat["setup_ms"] += (perf_counter() - tic) * 1000

    def evaluate(self, q, p=2, linear=False):
        tic = perf_counter()
        s = self.stat
        s["evals"] += 1
        c = self.c + self.J @ (q - self.q)
        s["reconstructed"] += len(c)
        s["minco_ms"] += (perf_counter() - tic) * 1000
        a = events(self.name, c, self.t, self.o, self.method, s)
        start = perf_counter()
        G = jacobian(a, self.J)
        ix = merge(a, G, self.t)
        a = a[ix]
        G = G[ix]
        s["constraints"] += len(a)
        delta = q - self.ref
        dc = 0.0003 * (self.K @ c)
        val = 0.5 * (dc * c).sum() + 0.55 * (delta**2).sum()
        extra = []
        rhs = []
        for B, v, w in zip(self.D, [1.25, 1.55], [2.1, 4.5]):
            u = B @ c
            mag = np.linalg.norm(u[:, :, :2], axis=2)
            du = u.copy()
            du[:, :, :2] *= (1 - v / mag.clip(1e-10)).clip(0)[:, :, None]
            du[:, :, 2] -= np.clip(u[:, :, 2], -w, w)
            val += 0.1 * (du**2).sum() / 7
            dc += 0.2 / 7 * (B.transpose(0, 2, 1) @ du)
            if linear:
                for part, m, limit in [
                    (slice(0, 2), mag, v),
                    (slice(2, 3), abs(u[:, :, 2]), w),
                ]:
                    use = m > 0.8 * limit
                    if use.any():
                        norm = np.zeros_like(u[use])
                        norm[:, part] = -u[use][:, part] / m[use, None]
                        extra.append(
                            ((B @ self.J)[use][:, :, None] * norm[:, None]).reshape(
                                len(norm), -1
                            )
                        )
                        rhs.extend(m[use] - limit)
        g = (self.J.reshape(-1, len(q)).T @ dc.reshape(-1, 3) + 1.1 * delta).ravel()
        h = (0.09 - a[:, 8]).clip(0)
        cost = 0.0
        grad = np.zeros_like(g)
        if h.max(initial=0) > 0:
            if p == 1:
                i = h.argmax()
                cost = 10 * h[i] ** 2
                grad = -20 * h[i] * G[i]
            else:
                size = np.linalg.norm(h, ord=p)
                cost = 10 * size**2
                grad = -20 * size * (h / size) ** (p - 1) @ G
        s["chain_ms"] += (perf_counter() - start) * 1000
        return val + cost, g + grad, c, a, G, g, extra, rhs
