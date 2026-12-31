"""Python bindings to the solid kernel. All geometry stays in float64."""

from protocol import *
from maps10 import Bmat
import ctypes as ct
import weakref

lib = ct.CDLL(str(OUT / "solid11.so"))
P, I, D = ct.c_void_p, ct.c_int, ct.c_double


def define(name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


create = define("create11", P, P, I, P, D, I, I, I, P, P, I)
free = define("free11", None, P)
stats = define("stats11", None, P, P)
reset = define("reset11", None, P)
dist = define("distance11", None, P, P, I, D, P, I, I)
proof = define("verify11", I, P, P, P, I, I, P, P, P)
# hit layout
DIST, ENTITY, NX, NY, BX, BY, OX, OY, YAW, TIME, L, H, SEG = range(13)


def arr(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def ptr(a):
    return a.ctypes.data


def bern(c, t):
    return np.ascontiguousarray(
        Bmat @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    )


def adjoint(h, J, radius):
    ix = h[:, SEG].astype(int)
    jac = (basis(h[:, TIME])[:, None, :] @ J[ix])[:, 0, :]
    return (
        jac[:, :, None] * (h[:, None, [NX, NY, YAW]] / np.array([1.0, 1.0, radius]))
    ).reshape(len(h), J.shape[-1] * 3)


def control(t):
    return response(tuple(t))


class Solid:
    def __init__(self, body, grid=None, dots=None, gate=0):
        self.body = b = arr(body)
        if (
            b.ndim != 2
            or b.shape[1] != 2
            or len(b) < 3
            or not np.isfinite(b).all()
            or np.any(np.linalg.norm(b - np.roll(b, 1, axis=0), axis=1) < 1e-12)
        ):
            raise ValueError("invalid footprint vertices")
        self.radius = np.linalg.norm(b, axis=1).max()
        self.r = 0.0 if grid is None else grid.r
        self.discs = False if grid is None else grid.discs
        if grid is None:
            d = arr(dots)
            if d.ndim != 2 or d.shape[1] not in (2, 3) or not np.isfinite(d).all():
                raise ValueError("invalid point or disc cloud")
            if d.shape[1] == 2:
                d = np.c_[d, np.zeros(len(d))]
            if (d[:, 2] < 0).any():
                raise ValueError("negative radius")
            self.d = d
            self.handle = create(
                ptr(b), len(b), ptr(self._origin()), 1.0, 0, 0, 0, None, ptr(d), len(d)
            )
        else:
            if dots is not None:
                raise ValueError("choose one obstacle source")
            self.mask = a = np.ascontiguousarray(grid.a, dtype=np.uint8)
            self.origin = origin = arr(grid.origin)
            if (
                not np.isfinite(origin).all()
                or origin.shape != (3,)
                or a.ndim != 2
                or not 0 < a.size < 2**31
                or not np.isfinite(grid.r)
                or grid.r <= 0
            ):
                raise ValueError("invalid grid")
            self.handle = create(
                ptr(b),
                len(b),
                ptr(origin),
                grid.r,
                *a.shape,
                int(grid.discs),
                ptr(a),
                None,
                0
            )
        weakref.finalize(self, free, self.handle)
        self.gate = gate
        if gate:
            prune(self.handle, 1)

    def _origin(self):
        self.origin = np.zeros(3)
        return self.origin

    def clear(self):
        reset(self.handle)

    def counts(self):
        u = np.empty(5, np.int64)
        stats(self.handle, ptr(u))
        return dict(
            zip(("poses", "pairs", "segments_checked", "splits", "depth"), map(int, u))
        )

    def query(self, p, cap=0.25, k=1, only=-999999):
        p = arr(p).reshape(-1, 3)
        if k < 1 or k > 1024 or not np.isfinite(cap) or cap <= 0 or len(p) >= 2**31:
            raise ValueError("invalid query")
        h = np.empty((len(p), k, 13))
        dist(self.handle, ptr(p), len(p), cap, ptr(h), k, only)
        return h[:, 0] if k == 1 else h

    def check(self, c, t, depth=11, all_segments=False):
        t = arr(t)
        if (
            not 0 <= depth <= 24
            or t.ndim != 1
            or c.shape != (len(t), 6, 3)
            or len(t) < 1
            or (t <= 0).any()
            or not np.isfinite(t).all()
            or not np.isfinite(c).all()
        ):
            raise ValueError("invalid time/polynomial")
        a = bern(c, t)
        h = np.zeros(13)
        s = np.empty(3)
        if all_segments:
            v = np.empty(len(t), np.int32)
        code = (axes if self.gate >= 2 else proof)(
            self.handle,
            ptr(a),
            ptr(t),
            len(t),
            depth,
            ptr(h),
            ptr(s),
            ptr(v) if all_segments else None,
        )
        return code, h, s, v if all_segments else None


scan = define("scan11", I, P, P, P, I, D, I, I, I, D, P, I)
qp = define("qp11", I, P, P, P, P, I, I, D, I, P, P)


def contacts(s, c, t, cap=0.145, bins=8, k=3, refine=0, merge=0.32, maxhits=None):
    n = len(t)
    m = maxhits or max(24, 9 * n)
    assert c.shape == (n, 6, 3) and t.shape == (n,) and bins > 0 and k > 0 and m > 0
    h = np.empty((m, 13))
    c = arr(c)
    t = arr(t)
    count = scan(s.handle, ptr(c), ptr(t), n, cap, bins, k, refine, merge, ptr(h), m)
    return h[:count]


def solve_qp(G, b, r, reg=0.002, sweeps=24, prior=None):
    G = arr(G)
    b = arr(b)
    r = arr(r)
    x = np.zeros_like(r) if prior is None else arr(prior)
    m, n = G.shape
    assert r.shape == x.shape == (n,) and b.shape == (m,) and reg > 0
    z = np.empty(n)
    dual = np.empty(m)
    it = qp(ptr(G), ptr(b), ptr(r), ptr(x), m, n, reg, sweeps, ptr(z), ptr(dual))
    return z, dual, it


ribbon_fn = define("ribbon11", D, P, P, P, I, I, D, D, D, P)


def ribbon(s, q, range_=9, target=0.133, bend=3.0, global_frame=False):
    q = arr(q)
    assert (
        q.ndim == 2 and q.shape[1] == 3 and 1 <= range_ <= 40 and 2 <= len(q) <= 10001
    )
    # Local tangents; in a stop-turn span use the current body axis.
    x = q[:, :2]
    v = np.gradient(x, axis=0)
    if global_frame:
        v[:] = x[-1] - x[0]
    norms = np.linalg.norm(v, axis=1)
    j = norms < 1e-7
    v = v / np.maximum(norms, 1e-7)[:, None]
    v[j] = np.c_[np.cos(q[j, 2]), np.sin(q[j, 2])]
    normals = arr(np.c_[-v[:, 1], v[:, 0]])
    z = np.empty_like(q)
    h = (s.radius * 2.0 + 0.52) / range_
    value = ribbon_fn(
        s.handle, ptr(q), ptr(normals), len(q) - 1, range_, h, target, bend, ptr(z)
    )
    if value < 0:
        raise ArithmeticError("no finite ribbon path")
    return z, value


axes = define("planes11", I, P, P, P, I, I, P, P, P)
prune = define("prune11", None, P, I)
dym = define("dynamic11", I, P, P, I, P)


def valid_dynamics(c, t, detail=False):
    c = arr(c)
    t = arr(t)
    out = np.full(5, np.inf)
    assert t.ndim == 1 and c.shape == (len(t), 6, 3) and len(t) > 0
    ok = dym(ptr(c), ptr(t), len(t), ptr(out))
    return (ok, out) if detail else bool(ok)
