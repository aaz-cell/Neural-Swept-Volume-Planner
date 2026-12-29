from scenes6 import *

native = ct.CDLL(str(out / "proof.so"))
native.coarse6.argtypes = [ptr, ct.c_int, arr, arr, ct.c_int, arr, arr]
native.coarse6.restype = None
native.witness6.argtypes = [ptr, arr, ct.c_double, ct.c_double, arr]
native.witness6.restype = ct.c_double
B = np.array(
    [[comb(i, j) / comb(5, j) if j <= i else 0 for j in range(6)] for i in range(6)]
)


def motion(dc, t, R):
    u = B @ (dc * t[:, None, None] ** np.arange(6)[None, :, None])
    return np.linalg.norm(u[:, :, :2], axis=2).max(1) + R * abs(u[:, :, 2]).max(1)


class Cache:
    def __init__(self, scene, c, s, mode):
        self.name, q, self.t, self.o = scene
        # A cache is scoped to one immutable scene, never shared across solves.
        self.t = np.ascontiguousarray(self.t, dtype=float).copy()
        self.o = np.ascontiguousarray(self.o, dtype=float).copy()
        if (
            self.o.shape != (len(self.o), 2)
            or not np.isfinite(self.o).all()
            or not np.isfinite(self.t).all()
            or (self.t <= 0).any()
        ):
            raise ValueError("invalid scene")
        self.s = s
        self.mode = mode
        self.R = np.linalg.norm(partition(self.name)[0], axis=1).max()
        self.c = c.copy()
        self.old = None
        if mode == "inc":
            self.old = self.coarse(c)

    def coarse(self, c):
        if (
            c.shape != (len(self.t), 6, 3)
            or not np.isfinite(c).all()
            or not c.flags.c_contiguous
            or c.dtype != np.float64
        ):
            raise ValueError("invalid polynomial")
        a = np.empty((len(c), 3))
        native.coarse6(world(self.name), len(c), c, self.t, len(self.o), self.o, a)
        self.s["extra"] += a[:, 2].sum()
        return a[:, :2].copy()

    def verify(self, c):
        s = self.s
        t = self.t
        s["checks"] += 1
        s["segments"] += len(t)
        if not self.mode:
            s["retest"] += len(t)
            return gate5(self.name, c, t, self.o)
        a = self.old
        if a is None:
            a = self.coarse(c)
        else:
            d = motion(c - self.c, t, self.R)
            a = a + np.c_[-d - 1e-9, d + 1e-9]
            s["same"] += sum((d == 0) & (a[:, 0] >= 0.09))
            s["transfer"] += sum((d > 0) & (a[:, 0] >= 0.09))
        idx = (a[:, 0] < 0.09) | ~np.isfinite(a).all(1)
        s["retest"] += sum(idx)
        v = np.zeros((len(t), 5))
        v[:, 0] = a[:, 1]
        v[:, 1] = a[:, 0]
        v[:, 3] = -1
        if idx.any():
            v[idx] = gate5(self.name, c[idx], t[idx], self.o)
        if self.mode == "inc":
            self.c = c.copy()
            self.old = v[:, [1, 0]].copy()
        return v


def match(a, G, t, prev):
    # A support shares three columns; identities are local to one fixed lift.
    m = len(a)
    info = np.zeros((m, 6))
    links = np.full(m, -1, int)
    if prev is None:
        return info, links
    old, g, y, b, step, age = prev
    starts = np.r_[0, t.cumsum()]
    times = lambda z: starts[z[:, 22].astype(int)] + z[:, 7]
    ta, to = times(a), times(old)
    ids = defaultdict(list)
    for j, k in enumerate(old[:, 0]):
        ids[k].append(j)
    pairs = []
    for i, k in enumerate(a[:, 0]):
        for j in ids[k]:
            dt = abs(ta[i] - to[j])
            if dt > 0.65:
                continue
            norm = a[i, 11:13] @ old[j, 11:13]
            if norm < 0.65:
                continue
            dist = np.linalg.norm(a[i, 9:11] - old[j, 9:11])
            if dist > 0.32:
                continue
            cos = G[i] @ g[j] / (np.linalg.norm(G[i]) * np.linalg.norm(g[j]) + 1e-12)
            if cos < 0.45:
                continue
            ci, cj = [
                np.linalg.norm(r.reshape(-1, 3), axis=1) > 0.01 for r in [G[i], g[j]]
            ]
            overlap = sum(ci & cj) / max(1, sum(ci | cj))
            if overlap:
                pairs.append((norm * cos * overlap * np.exp(-dt - 0.8 * dist), i, j))
    used = set()
    for conf, i, j in sorted(pairs, reverse=True):
        if j in used or links[i] >= 0:
            continue
        used.add(j)
        links[i] = j
        actual = b[j] - (0.096 - a[i, 8])
        info[i] = [y[j], b[j], actual, actual - g[j] @ step, age[j] + 1, min(1.0, conf)]
    return info, links


def features(c, t, a, G, b, r, R, h):
    k = a[:, 22].astype(int)
    u = a[:, 7]
    p, v, acc = [(basis(u, j)[:, None, :] @ c[k])[:, 0] for j in range(3)]
    local = lambda w: (rot(-p[:, 2]) @ w[:, :, None])[:, :, 0]
    speed = np.linalg.norm(v[:, :2], axis=1)
    curv = (v[:, 0] * acc[:, 1] - v[:, 1] * acc[:, 0]) / np.maximum(speed, 0.08) ** 3
    norm = np.linalg.norm(G, axis=1)
    unit = G / np.maximum(norm[:, None], 1e-7)
    return np.c_[
        a[:, 8],
        b,
        u / t[k],
        (np.r_[0, t.cumsum()][k] + u) / t.sum(),
        local(a[:, 9:11] - p[:, :2]),
        local(a[:, 11:13]),
        local(a[:, 13:15]),
        a[:, 15] / R,
        norm,
        abs(G) @ r,
        np.full(len(a), r.max()),
        np.full(len(a), R),
        np.full(len(a), G.shape[1] / 3),
        speed,
        v[:, 2],
        curv.clip(-5, 5),
        h,
        unit @ unit.mean(0),
        h[:, 5] == 0,
        analytic(G, b),
    ]
