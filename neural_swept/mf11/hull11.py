"""Independent area replay with GEOS hulls of linearized footprint curves.
This code does not call the online distance or subdivision kernel.
"""

from protocol import *
from maps10 import Bmat
import shapely as geos


def enclose(g, body, b):
    # b[segment,Bezier coefficient,component] in world coordinates.
    # R(theta_c+e)v = w + e*w^perp + residual, |residual|<=.5*|v|*e^2.
    a = b[:, :, 2]
    lo = a.min(1)
    hi = a.max(1)
    m = (lo + hi) * 0.5
    R = np.linalg.norm(body, axis=1).max()
    err = 0.5 * R * ((hi - lo) / 2) ** 2 + 2.0e-8
    base = body @ old.rot(m - g.origin[2]).transpose(0, 2, 1)
    n = np.stack((-base[:, :, 1], base[:, :, 0]), -1)
    pts = (
        g.local(b[:, :, :2])[:, :, None, :]
        + base[:, None, :, :]
        + (a - m[:, None])[:, :, None, None] * n[:, None, :, :]
    )
    border = np.minimum(pts, g.size - pts).min((1, 2, 3))
    if len(g.ij):
        hull = geos.convex_hull(geos.multipoints(pts.reshape(len(b), -1, 2)))
        ix, d = g.tree.query_nearest(hull, return_distance=True, all_matches=False)
        if len(ix[0]) != len(b):
            raise ValueError("invalid empty geometry in audit")
        border[ix[0]] = np.minimum(border[ix[0]], d - (0.5 * g.r if g.discs else 0))
    return border - err


def clip(b):
    left = [b[:, 0]]
    right = [b[:, -1]]
    for _ in range(5):
        b = 0.5 * (b[:, 1:] + b[:, :-1])
        left.append(b[:, 0])
        right.append(b[:, -1])
    return np.vstack([np.stack(left, 1), np.stack(right[::-1], 1)])


def audit_hulls(g, body, c, t, levels=4):
    ctrl = Bmat @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    ids = np.arange(len(t))
    lower = np.inf
    upper = np.inf
    calls = 0
    unresolved = 0
    for k in range(levels + 1):
        d = enclose(g, body, ctrl)
        calls += len(d)
        ok = (d >= SAFE) & np.isfinite(d)
        lower = min(lower, d[ok].min(initial=np.inf))
        if ok.all():
            break
        if k < levels:
            ctrl = clip(ctrl[~ok])
            ids = np.tile(ids[~ok], 2)
        else:
            # A non-convex contour may be safe while its convex hull is not.
            # Replay every original segment with any unproved subinterval from scratch.
            ix = np.unique(ids[~ok])
            unresolved = len(ix)
            for j in range(0, len(ix), 12):
                v = ix[j : j + 12]
                status, lo, hi, extra = certify(g, body, c[v], t[v])
                calls += extra
                if status != "ok":
                    return status, -np.inf, hi, calls, unresolved
                lower = min(lower, lo)
                upper = min(upper, hi)
    # Validation-independent upper estimate (sampled; never used as a lower bound).
    p = basis(np.array(0.5)) @ (c * t[:, None, None] ** np.arange(6)[None, :, None])
    sample = g.distances(body, p)
    if not np.isfinite(sample).all():
        return "invalid", -np.inf, -np.inf, calls, unresolved
    upper = min(upper, sample.min())
    if upper < SAFE:
        return "witness", -np.inf, upper, calls, unresolved
    return "ok", lower, upper, calls + len(t), unresolved


def verify_hulls():
    from solid11 import Solid

    rng = np.random.default_rng(1124)
    rows = []
    for name in ("circle", "rect", "long", "hook", "U", "L", "asym", "jackal"):
        for disc in [False, True]:
            g = Grid(
                rng.uniform(size=(20, 23)) < 0.03, 0.43, [-1, 1, 0.43], disc
            ).setup()
            b = partition(name)[0]
            t = np.full(220, 1.73)
            q = np.c_[
                g.world(rng.uniform([2, 2], [18, 20], (221, 2))),
                rng.uniform(-4, 4, 221),
            ]
            c = coeff(q, t)
            # Samples include random high rotations and narrow safe intervals.
            for fac in [0.08, 0.3, 1.0]:
                a = t * fac
                ctrl = Bmat @ (c * a[:, None, None] ** np.arange(6)[None, :, None])
                low = enclose(g, b, ctrl)
                pts = (basis(a[:, None] * np.linspace(0, 1, 17)) @ c).reshape(-1, 3)
                sample = g.distances(b, pts).reshape(len(a), -1).min(1)
                assert (low <= sample + 1e-9).all()
                rows.append(
                    dict(
                        name=name,
                        discs=disc,
                        fraction=fac,
                        n=len(a),
                        certified=int((low >= SAFE).sum()),
                        max_excess=max(low - sample),
                    )
                )
    write(OUT / "hull_bounds.csv", rows)
    print(
        "intervals",
        sum(r["n"] for r in rows),
        "accepted",
        sum(r["certified"] for r in rows),
        "max excess",
        max(r["max_excess"] for r in rows),
    )


if __name__ == "__main__":
    verify_hulls()
