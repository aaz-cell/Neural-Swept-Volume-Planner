"""11.75. Check inscribed material, with interval compression instead of BFS."""

from range11 import *
from scipy.ndimage import label

probe = ct.CDLL(str(OUT / "shadow11.so")).shadow11
probe.argtypes = [P, P, I, I, P, P]
probe.restype = I


def shadow(s, ends, *, f=2, offset=True, mask=None):
    if s.r >= 0.1 or s.discs:
        return reference(s, ends)
    u = arr(ends)
    values = np.zeros(8)
    if u.shape != (2, 3) or not np.isfinite(u).all():
        raise ValueError("expected two finite poses")
    address = None
    if mask is not None:
        if (
            mask.shape != tuple(f * m for m in s.mask.shape)
            or mask.dtype != np.uint8
            or not mask.flags.c_contiguous
        ):
            raise ValueError("wrong raster")
        address = ptr(mask)
    code = probe(s.handle, ptr(u), f, int(offset), ptr(values), address)
    return code, dict(
        portal_code=code,
        ball=values[0],
        extent=values[1],
        portal_cells=int(values[2]),
        portal_edges=int(values[3]),
        portal_pairs=int(values[4]),
        portal_runs=int(values[5]),
        origin_x=values[6],
        origin_y=values[7],
    )


def test_shadow():
    pin()
    shapes()
    rng = np.random.default_rng(117501)
    report = []
    for i in range(240):
        name = ["rect", "U", "recess11", "chisel11", "long", "hook", "jackal", "L"][
            i % 8
        ]
        b = partition(name)[0]
        cells = rng.random((33, 36)) < rng.choice([0.0, 0.005, 0.01, 0.03, 0.15])
        pitch = rng.uniform(0.025, 0.098)
        g = Grid(cells, pitch, rng.normal(size=3)).setup()
        p = np.c_[g.world(rng.integers(6, 26, (2, 2))), rng.uniform(-4, 4, 2)]
        s = Solid(b, g, gate=1)
        for f in (1, 2, 4):
            a = np.zeros((cells.shape[0] * f, cells.shape[1] * f), np.uint8)
            status, r = shadow(s, p, f=f, mask=a)
            assert status == shadow(s, p, f=f)[0], (i, f, name)
            m = arr([r["origin_x"], r["origin_y"]])
            poly = sh.Polygon(b)
            assert (
                poly.contains(sh.Point(m))
                and abs(poly.boundary.distance(sh.Point(m)) - r["ball"]) < 1.0e-10
            )
            center = g.local(p[:, :2] + rot(p[:, 2]) @ m)
            if (center < 0.0).any() or (center >= g.size).any():
                assert status == -1 and not np.any(a)
                report.append(dict(i=i, name=name, f=f, pixels=0, **r))
                continue
            assert status in (0, 1)
            # Independently enumerate maximum subcell-to-pixel distances,
            # with the closed walls as one additional constraint.
            v, u = np.indices(a.shape)
            d2 = np.minimum.reduce([v + 1, u + 1, a.shape[0] - v, a.shape[1] - u]) ** 2
            for j, k in np.argwhere(cells):
                dx = np.maximum(0, np.maximum(u + 1 - f * (k + 1), f * k - u))
                dy = np.maximum(0, np.maximum(v + 1 - f * (j + 1), f * j - v))
                d2 = np.minimum(d2, dx * dx + dy * dy)
            assert np.array_equal(a, d2 >= (f * r["extent"]) ** 2 - 1.0e-8), (i, f)
            ij = np.floor(center[:, ::-1] * f / pitch).astype(int)
            codes = label(a, structure=np.ones((3, 3), int))[0]
            x, y = codes[tuple(ij.T)]
            assert int(bool(x and x == y)) == status
            report.append(dict(i=i, name=name, f=f, pixels=a.size, **r))
    print(
        "independent subcell rasters",
        len(report),
        sum(x["pixels"] for x in report),
        collections.Counter(x["portal_code"] for x in report),
    )
    write(OUT / "shadow_tests.csv", report)


class Once(More):
    portal_screen = staticmethod(functools.partial(shadow, f=1))


class Sweep(More):
    portal_screen = staticmethod(shadow)


class Four(More):
    portal_screen = staticmethod(functools.partial(shadow, f=4))


class Turn(Twice):
    portal_screen = staticmethod(shadow)


def bypass(s, ends):
    return -1, dict(portal_code=-1)


class Blind(More):
    portal_screen = staticmethod(bypass)


POLICIES = {
    "full": More,
    "none": Blind,
    "once": Once,
    "sweep": Sweep,
    "four": Four,
    "turn": Turn,
}


def compute(g, sc, name, key, cap):
    return window(g, sc, name, "axial", cap, review=POLICIES[key])


def evaluate_shadow(split):
    ext = {"source": fine, "population": 72} if split == "fine" else {}
    tag = "shadow_" + split
    paired11.compare(
        tag,
        split,
        False,
        list(POLICIES),
        35.0,
        117502,
        compute,
        more,
        stamp=dict(subcells=[1, 2, 4], base="full", main="sweep", limit=120000),
        **ext
    )
    positives = {
        r["uid"]
        for t in ["runs_", "range_diag_", "shadow_"]
        for r in read(OUT / (t + split + ".csv"))
        if int(r["success"])
    }
    v = read(OUT / (tag + ".csv"))
    for (method,), rec in group(v, "method").items():
        assert all(r["uid"] not in positives for r in rec if r["portal_code"] == "0")
        print(method, "portal_ms", np.mean([float(r["portal_ms"]) for r in rec]))


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test_shadow()
        else:
            evaluate_shadow(k)
