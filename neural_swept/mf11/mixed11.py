"""Optional off-grid solids. Each OBB is (cx,cy,yaw,half_width,half_height)
and each disk is (cx,cy,r). Scene coordinates are in metres and radians.
No world boundary is assumed. Set it explicitly with wall boxes if needed.
"""

from repair11 import *
from flow11 import limits
from hull11 import clip
import shapely as geos

_mixed = ct.CDLL(str(OUT / "mixed11.so")).mixed11
_mixed.argtypes = [P, I, P, I, P, I, P, I, P]
_mixed.restype = None


class Entities:
    def __init__(self, body, boxes=(), discs=()):
        self.body = arr(body)
        self.boxes = arr(boxes).reshape(-1, 5)
        self.discs = arr(discs).reshape(-1, 3)
        self.n = len(self.boxes) + len(self.discs)
        if (
            not self.n
            or self.n >= 2**30
            or not all(
                np.isfinite(u).all() for u in [self.body, self.boxes, self.discs]
            )
        ):
            raise ValueError("invalid scene")
        if (
            self.body.ndim != 2
            or self.body.shape[1] != 2
            or len(self.body) < 3
            or np.any(
                np.linalg.norm(
                    np.diff(np.vstack((self.body, self.body[0])), axis=0), axis=1
                )
                < 1e-12
            )
            or not geos.Polygon(self.body).is_valid
        ):
            raise ValueError("invalid polygon")
        if np.any(self.boxes[:, 3:] <= 0) or np.any(self.discs[:, 2] < 0):
            raise ValueError("invalid extent")
        self.radius = np.linalg.norm(self.body, axis=1).max()
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        self.solids = np.array(
            [
                geos.Polygon(corners * [a, b] @ old.rot(theta).T + [x, y])
                for x, y, theta, a, b in self.boxes
            ]
            + [geos.Point(x, y) for x, y, _ in self.discs]
        )
        self.buffer = np.r_[np.zeros(len(self.boxes)), self.discs[:, 2]]
        self.pairs = 0

    def query(self, poses):
        p = arr(poses).reshape(-1, 3)
        if len(p) >= 2**30 or not np.isfinite(p).all():
            raise ValueError("invalid states")
        hits = np.empty((len(p), self.n, 13))
        _mixed(
            ptr(self.body),
            len(self.body),
            ptr(self.boxes),
            len(self.boxes),
            ptr(self.discs),
            len(self.discs),
            ptr(p),
            len(p),
            ptr(hits),
        )
        if not np.isfinite(hits).all():
            raise ArithmeticError("invalid contact")
        self.pairs += len(p) * self.n
        return hits

    def reference(self, poses):
        p = arr(poses).reshape(-1, 3)
        polygons = geos.polygons(
            self.body @ old.rot(p[:, 2]).transpose(0, 2, 1) + p[:, None, :2]
        )
        d = geos.distance(polygons[:, None], self.solids[None, :]) - self.buffer
        return np.maximum(d, 0)

    def prove(self, c, t, depth=11, independent=False):
        if (
            c.shape != (len(t), 6, 3)
            or len(t) < 1
            or (t <= 0).any()
            or not np.isfinite(t).all()
            or not np.isfinite(c).all()
            or depth < 0
        ):
            raise ValueError("invalid trajectory")
        b = bern(c, t)
        ids = np.arange(len(t))
        l = np.zeros(len(t))
        h = t
        low = np.inf
        upper = np.inf
        for i in range(depth + 1):
            # Use endpoint velocity control points instead of displacement on replay.
            mid = np.einsum(
                "j,ijk->ik", np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0]) / 32, b
            )
            if independent:
                derivative = np.diff(b, axis=1) * 2.5
                err = (
                    np.linalg.norm(derivative[:, :, :2], axis=-1)
                    + self.radius * np.abs(derivative[:, :, 2])
                ).max(1)
                val = self.reference(mid).min(1)
            else:
                change = b - mid[:, None, :]
                err = (
                    np.linalg.norm(change[:, :, :2], axis=-1)
                    + self.radius * np.abs(change[:, :, 2])
                ).max(1)
                hits = self.query(mid)
                val = hits[:, :, 0].min(1)
            if not np.isfinite(err + val).all():
                return "invalid", None, -np.inf, np.nan
            est = val - err - 2.0e-8
            ok = est >= SAFE
            upper = min(upper, val.min())
            low = min(low, est[ok].min(initial=np.inf))
            if ok.all():
                return "ok", None, low, upper
            if val.min() < SAFE or i == depth or len(b) >= 32000:
                r = "witness" if val.min() < SAFE else "unresolved"
                if independent:
                    return r, None, -np.inf, upper
                j = val.argmin()
                w = hits[j, hits[j, :, 0].argmin()].copy()
                w[TIME:] = [(l[j] + h[j]) * 0.5, l[j], h[j], ids[j]]
                return r, w, -np.inf, upper
            b = clip(b[~ok])
            ids = np.tile(ids[~ok], 2)
            l, h = l[~ok], h[~ok]
            m = (l + h) / 2
            l, h = np.r_[l, m], np.r_[m, h]
        raise ArithmeticError("unreachable")

    def repair(self, q, t, steps=8, cap=35.0):
        st = now()
        pair0 = self.pairs
        q, t = arr(q), arr(t)
        if (
            q.shape != (len(t) + 1, 3)
            or len(t) < 2
            or not (
                np.isfinite(q).all()
                and np.isfinite(t).all()
                and (t > 0).all()
                and np.isfinite(cap)
                and cap > 0
            )
            or steps < 0
        ):
            raise ValueError("invalid window")
        c = coeff(q, t)
        J = control(t)
        times = (t[:, None] * np.linspace(0, 1, 9)).ravel()
        ids = np.arange(len(t)).repeat(9)
        hist = []
        for i in range(steps + 1):
            if ms(st) > cap:
                why = "timeout"
                break
            why, w, lower, upper = self.prove(c, t)
            hist.append(float(upper))
            if why == "ok":
                if np.min(limits(c, t)[0]) != 1:
                    why = "dynamics"
                elif not dynamic_ok(metrics(c, t)):
                    why = "sampled_dynamics"
                elif (
                    np.max(abs(joints(c, t)[1, 0] - bc0(q)[:3])) > 1e-7
                    or np.max(abs(joints(c, t)[0, -1] - bc0(q)[3:])) > 1e-7
                ):
                    why = "pva"
                break
            if why == "invalid" or i == steps:
                break
            ev = self.query((basis(times)[:, None] @ c[ids])[:, 0, :])
            ev[:, :, SEG] = ids[:, None]
            ev[:, :, TIME] = times[:, None]
            h = np.vstack([w, ev[ev[:, :, 0] < 0.14]])
            c, _ = step(c, t, J, self, h, cfg("fast_base"), j=i)
        cost = ms(st)
        if cost > cap:
            why = "timeout"
        audit_ms = 0.0
        if why == "ok":
            tic = now()
            other, _, lo, _ = self.prove(c, t, independent=True)
            audit_ms = ms(tic)
            if other != "ok":
                why = "audit_" + other
            else:
                lower = max(lower, lo)
        return dict(
            reason=why,
            success=int(why == "ok"),
            ms=cost,
            queries=self.pairs - pair0,
            audit_ms=audit_ms,
            lower=lower if why == "ok" else None,
            values=hist,
        ), (c if why == "ok" else None)
