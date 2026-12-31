"""Upper bounds on attainable clearance. Never used to accept a trajectory."""

from atlas11 import Atlas, prepare, original, NEAR, OrderedDict
from protocol import *
import ctypes as ct
from fractions import Fraction as Q
import shapely as sh

P, I, D = ct.c_void_p, ct.c_int, ct.c_double
lib = ct.CDLL(str(OUT / "outer_int11.so"))


def bind(name, *types):
    f = getattr(lib, "outer_" + name + "11")
    f.argtypes = types
    f.restype = I
    return f


fixed = bind("endpoint", P, I, P, P, D, I, I, I, P, P)
masks = bind("cells", P, I, P, I, I, P, P)
marker_box = bind("marker", P, P, P)
unit = 2**40
PI2 = 1727108826178


def arr(x):
    return np.ascontiguousarray(x, np.float64)


def interior(b, m):
    # Exact parity test for the binary coordinates.
    x, y = map(Q, m)
    n = 0
    for v, w in zip(b, np.roll(b, 1, axis=0)):
        a, d = map(Q, v)
        c, e = map(Q, w)
        z = (c - a) * (y - d) - (x - a) * (e - d)
        assert z or not (min(a, c) <= x <= max(a, c) and min(d, e) <= y <= max(d, e))
        if d <= y < e and z > 0:
            n += 1
        if e <= y < d and z < 0:
            n -= 1
    return bool(n)


def witness(g, b, q):
    assert g.a.dtype == np.bool_ and g.a.ndim == 2
    body, p, o = map(arr, [b, q, g.origin])
    assert body.ndim == 2 and body.shape[1] == 2 and p.shape == o.shape == (3,)
    out = np.zeros(2, np.int64)
    oc = np.ascontiguousarray(g.a, np.uint8)
    ans = fixed(
        body.ctypes.data,
        len(body),
        p.ctypes.data,
        o.ctypes.data,
        g.r,
        *oc.shape,
        int(g.discs),
        oc.ctypes.data,
        out.ctypes.data,
    )
    assert ans >= 0
    return int(out[0]) if ans else None


class IntegerCover(Atlas):
    def __init__(self, name, f, k, near_point=None):
        self.name = name
        self.f = f
        self.k = k
        self.r = 1.0
        b = arr(partition(name)[0])
        self.marker = arr([0.0, -0.12] if name == "U" else [0.0, 0.0])
        if near_point is None:
            assert interior(b, self.marker)
        else:
            # A material point strictly within 90 mm proves this auxiliary
            # marker must stay in the open workspace on every safe path.
            self.marker = arr(near_point)
            material = arr([0.0, -0.10001])
            assert self.marker.shape == (2,) and interior(b, material)
            assert (
                sum((Q(x) - Q(y)) ** 2 for x, y in zip(material, self.marker))
                < Q(9, 100) ** 2
            )
        assert sh.Polygon(b).is_valid
        self.masks = np.empty((f, f, k), np.uint8)
        self.ports = {}
        self.recent = OrderedDict()
        self.meta = np.zeros(3, np.int64)
        ok = masks(
            b.ctypes.data,
            len(b),
            self.marker.ctypes.data,
            f,
            k,
            self.masks.ctypes.data,
            self.meta.ctypes.data,
        )
        if ok != 1:
            raise ValueError("unsupported interval resolution")
        self.pad = SAFE - int(self.meta[0]) / (1 << 26)

    def validate_index(self, p):
        # The actual interval must fit a 10 nm neighbourhood of the chosen
        # closed box. Clipping an endpoint onto that box uses <1 micrometre
        # of the extra geometric allowance charged when making the mask.
        p = arr(p)
        assert p.shape == (3,)
        b = np.empty(6, np.int64)
        assert marker_box(p.ctypes.data, self.marker.ctypes.data, b.ctypes.data) == 1
        b = list(map(int, b))
        x, y = map(int, np.floor((p[:2] + old.rot(p[2]) @ self.marker) * self.f))
        w = int(np.rint(p[2] * self.k / (2 * np.pi)))
        for j, z in ((0, x), (2, y)):
            assert (
                max(z * unit - b[j] * self.f, b[j + 1] * self.f - (z + 1) * unit)
                * 10**8
                <= unit * self.f
            )
        bounds = [a * self.k - 4 * w * t for t in (PI2, PI2 + 1) for a in b[4:]]
        assert (max(map(abs, bounds)) - 2 * PI2) * 10**8 <= unit * self.k
        return y, x, w % self.k


def geometry_tests():
    rng = np.random.default_rng(116201)
    rows = []
    for name in ["U", "L", "rect", "jackal"]:
        c = IntegerCover(name, 24, 128)
        b = partition(name)[0]
        single = np.zeros((7, 7), bool)
        single[3, 3] = True
        g = Grid(single, 1.0).setup()
        z = np.column_stack(np.nonzero(c.masks))
        count = 0
        gap = 0.0
        for bit, (i, j) in enumerate(NEAR):
            candidates = z[(c.masks[tuple(z.T)] & (1 << bit)) != 0]
            if not len(candidates):
                continue
            chosen = candidates[rng.integers(0, len(candidates), 450)]
            for u in [rng.uniform(size=chosen.shape), rng.integers(0, 2, chosen.shape)]:
                y, x, a = ((chosen + u) / np.array([24, 24, 128])).T
                p = np.c_[x + 3 - j, y + 3 - i, (a - 0.5 / 128) * 2 * np.pi]
                mx = g.distances(b - c.marker, p).max()
                assert mx < SAFE
                gap = max(gap, mx)
                count += len(x)
        for disc in [0, 1]:
            mask = rng.random((12, 11)) < 0.24
            for h in (0.05, 0.15, 1.0):
                g = Grid(mask, h, [-1.5, 2.0, 0.0], bool(disc)).setup()
                p = rng.uniform(size=(2600, 3)) * [11 * h, 12 * h, 60.0] + [
                    -1.5,
                    2.0,
                    -30.0,
                ]
                clearance = g.distances(b, p)
                bad = np.array([witness(g, b, q) is not None for q in p])
                assert np.all(clearance[bad] < SAFE)
                rows.append(
                    dict(
                        name=name,
                        disc=disc,
                        pitch=h,
                        n=len(p),
                        negative=bad.sum(),
                        miss_below=(clearance[~bad] < 0.08999).sum(),
                        worst=clearance[bad].max(initial=0.0),
                        voxel_tested=count,
                        voxel_peak=gap,
                        pad=c.pad,
                    )
                )
    write(OUT / "exclusion_tests.csv", rows)
    print(
        "single poses",
        sum(a["n"] for a in rows),
        "missed below 89.99mm",
        sum(a["miss_below"] for a in rows),
        "box samples",
        sum(a["voxel_tested"] for a in rows[::6]),
        flush=True,
    )


def inputs(split):
    if split == "original":
        for i, j in enumerate(old.spec()):
            g, t = prepare(j)
            yield i, g, list(zip(original(j), t, strict=True))
    else:
        from holdout_bound11 import inputs

        yield from inputs(split)


def run(split):
    pin()
    atlases = {}
    records = []
    tags = collections.Counter()
    if split == "original":
        fixed_labels = {r["uid"]: r["outcome"] for r in read(OUT / "closure.csv")}
        route_labels = {
            r["uid"]: r["certificate"] for r in read(OUT / "bracket_audit.csv")
        }
    else:
        other = {r["uid"]: r for r in read(OUT / ("reach_" + split + "_48_256.csv"))}
    for i, g, cases in inputs(split):
        name = cases[0][0][0]["name"]
        body = partition(name)[0]
        cover = None
        if name in ("L", "U") and g.r == 1.0 and np.max(abs(g.origin)) == 0.0:
            if name not in atlases:
                atlases[name] = IntegerCover(
                    name, *((24, 128) if name == "L" else (48, 256))
                )
            cover = atlases[name]
            classify, info = cover.solve(g)
        for (m, sc), t in cases:
            assert m["name"] == name
            uid = m.get("uid", key(m))
            row = dict(
                uid=uid, dataset=m["dataset"], map=m["map"], name=name, front=m["front"]
            )
            if cover:
                row.update(
                    f=cover.f,
                    k=cover.k,
                    components=info[0],
                    nodes=info[1],
                    links=info[2],
                )
            params = {
                "route": np.c_[
                    g.world(np.asarray(t[1:3])),
                    np.full(2, np.pi / 2 if g.discs else g.origin[2]),
                ]
            }
            if sc is not None:
                params["local"] = sc[1][[0, -1]]
            for what, q in params.items():
                labels = [witness(g, body, p) for p in q]
                isfixed = labels != [None, None]
                state = "fixed" if isfixed else "undetermined"
                if cover and not isfixed:
                    for p in q:
                        cover.validate_index(p)
                    u, v = classify(q)
                    if u != v:
                        state = "separated"
                    row.update({what + "_a": u, what + "_b": v})
                first = m["front"] == "endpoint"
                if first:
                    goal = "fixed"
                elif split != "original":
                    goal = {"blocked": "separated", "fixed": "fixed"}.get(
                        other[uid][what], "undetermined"
                    )
                elif what == "local":
                    goal = {
                        "fixed_endpoint": "fixed",
                        "geometry_path": "separated",
                    }.get(fixed_labels[uid], "undetermined")
                else:
                    goal = (
                        "separated" if route_labels[uid] == "cspace" else "undetermined"
                    )
                row[what] = state
                row[what + "_expected"] = goal
                row[what + "_first"] = labels[0]
                row[what + "_last"] = labels[1]
                tags[what, state] += 1
                if state != goal:
                    print("recheck", split, uid, what, state, goal, flush=True)
            records.append(row)
        if i % 75 == 0:
            print(split, i, len(records), flush=True)
    write(OUT / ("exclusions_" + split + ".csv"), records)
    for name, c in atlases.items():
        digest = hashlib.sha256(c.masks.tobytes()).hexdigest()
        dump(
            OUT / "exclusions" / f"{name}_meta.json",
            dict(
                f=c.f,
                k=c.k,
                marker=c.marker.tolist(),
                details=c.meta.tolist(),
                sha=digest,
            ),
        )
        atomic(OUT / "exclusions" / f"{name}.bin", c.masks.tobytes())
    print(split, len(records), tags)
    assert all(
        row[w] == row[w + "_expected"]
        for row in records
        for w in ("route", "local")
        if w in row
    )


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "test":
            geometry_tests()
        else:
            run(s)
