"""Batch adapter for the unchanged MF10 certify / audit_grid temporal code."""

from solid11 import *
from repair11 import audit, metrics

review = ct.CDLL(str(OUT / "review11.so")).review11
review.argtypes = [P, I, I, D, I, P, P, I, P, I, P, P]
review.restype = I


class Review:
    def __getattr__(self, k):
        # Only distances() changes. Independent GEOS gates read the original tree.
        return getattr(self._grid, k)

    def __init__(self, g):
        self._grid = g
        self.map = np.ascontiguousarray(g.a, dtype=np.uint8)
        self.r = float(g.r)
        self.origin = arr(g.origin)
        self.disc = int(g.discs)
        self.pairs = self.cells = self.n = 0
        if (
            self.map.ndim != 2
            or min(self.map.shape) < 1
            or max(self.map.shape) > 1000000
        ):
            raise ValueError("bad grid dimensions")
        if (
            not 1.0e-6 <= self.r <= 1.0e4
            or self.origin.shape != (3,)
            or not np.isfinite(self.origin).all()
            or self.disc not in [0, 1]
        ):
            raise ValueError("invalid map geometry")

    def distances(self, body, p):
        b = arr(body)
        a = arr(p)
        if (
            b.ndim != 2
            or a.ndim != 2
            or b.shape[1] != 2
            or a.shape[1] != 3
            or not (3 <= len(b) <= 10000)
            or len(a) >= 1 << 30
        ):
            raise ValueError("bad batch dimensions")
        if (
            not np.isfinite(a).all()
            or not np.isfinite(b).all()
            or np.max(abs(a), initial=0.0) > 1.0e8
        ):
            raise ValueError("invalid input values")
        vals = np.empty(len(a))
        info = np.zeros(2, np.int64)
        ok = review(
            ptr(self.map),
            *self.map.shape,
            self.r,
            self.disc,
            ptr(self.origin),
            ptr(b),
            len(b),
            ptr(a),
            len(a),
            ptr(vals),
            ptr(info)
        )
        if not ok:
            raise ValueError("invalid area distance evaluation")
        self.pairs += int(info[0])
        self.cells += int(info[1])
        self.n += len(p)
        # Tiny inward guard, in addition to the historical 10 nm interval pad.
        return vals - 1.0e-10


def test():
    rng = np.random.default_rng(114901)
    names = ["U", "L", "long", "rect", "circle", "jackal"]
    rows = []
    for i in range(120):
        occ = rng.uniform(size=(15, 17)) < (0.0 if i < 10 else rng.uniform(0.05, 0.5))
        p = [0.05, 0.15, 0.45, 1.0, 1.25][i % 5]
        origin = rng.normal(0.0, np.array([50.0, 50.0, 9.0]))
        g = Grid(occ, p, origin, bool((i // 6) % 2)).setup()
        a = Review(g)
        name = names[i % len(names)]
        body = partition(name)[0]
        q = rng.uniform(-1, 1, (350, 3))
        q[:, :2] = g.world(q[:, :2] * np.array([8, 10]) + [7, 8])
        q[:, 2] *= 10
        # Parallel edges and angular winding, cell containment, edges, boundaries.
        q[:70, 2] = origin[2] + np.arange(70) * 0.5 * np.pi
        q[:40, :2] = g.world(rng.integers(1, 13, (40, 2)))
        delta = a.distances(body, q) - g.distances(body, q)
        err = np.max(abs(delta))
        assert err < 5.0e-9 and np.max(delta) < 1.0e-10, (i, err, np.max(delta))
        rows.append(
            dict(
                trial=i,
                shape=name,
                n=len(q),
                disc=a.disc,
                pitch=p,
                max_error=err,
                optimism=delta.max(),
                pairs=a.pairs,
            )
        )
    write(OUT / "review_tests.csv", rows)
    print(
        "poses",
        sum(x["n"] for x in rows),
        "max abs",
        max(x["max_error"] for x in rows),
        "maximum upward error",
        max(x["optimism"] for x in rows),
        flush=True,
    )


if __name__ == "__main__":
    test()
