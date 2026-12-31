"""11.65. One dispatch, both archival temporal schedules. Exact same work limits."""

from review11 import *
from protocol import load as problems
from integer11 import window, audit_window, paired11
from door11 import screen
from data7 import coeff

fn = ct.CDLL(str(OUT / "fused11.so")).fused11
fn.argtypes = [P, I, I, D, I, P, P, I, D, P, P, P, I, P, P]
fn.restype = I


class Fused(Review):
    def review_trajectory(self, b, c, t):
        b, c, t = map(arr, (b, c, t))
        if (
            b.ndim != 2
            or b.shape[1] != 2
            or not 3 <= len(b) <= 10000
            or t.ndim != 1
            or c.shape != (len(t), 6, 3)
            or not 0 < len(t) <= 100000
            or not np.isfinite(b).all()
            or not np.isfinite(c).all()
            or not np.isfinite(t).all()
            or (t <= 0).any()
        ):
            raise ValueError("bad controls for verification")
        ctrl = bern(c, t)
        if not np.isfinite(ctrl).all():
            raise ValueError("nonfinite hull")
        rad = np.linalg.norm(b, axis=1).max()
        result = np.empty(2)
        info = np.zeros(4, np.int64)
        code = getattr(type(self), "binding", fn)(
            ptr(self.map),
            *self.map.shape,
            self.r,
            self.disc,
            ptr(self.origin),
            ptr(b),
            len(b),
            rad,
            ptr(c),
            ptr(t),
            ptr(ctrl),
            len(t),
            ptr(result),
            ptr(info),
        )
        if code < 0:
            raise ValueError("bad pose or geometry")
        self.pairs += int(info[2])
        self.cells += int(info[3])
        self.n += int(info[1])
        return (
            ("witness", "ok", "unresolved", "independent")[code],
            result[0],
            result[1],
            int(info[0]),
        )


def slow(g, b, c, t):
    code, l, u, n = certify(g, b, c, t)
    if code == "ok":
        try:
            old.audit_grid(g, b, c, t)
        except AssertionError:
            code = "independent"
    return code, l, u, n


def compare(g, b, c, t, record):
    for k in ["scan", "fused"]:
        tick = time.perf_counter()
        if k == "scan":
            grid = Review(g)
            status, lo, hi, count = slow(grid, b, c, t)
        else:
            grid = Fused(g)
            status, lo, hi, count = grid.review_trajectory(b, c, t)
        dt = (time.perf_counter() - tick) * 1000
        record.update(
            {
                k + "_ms": dt,
                k + "_code": status,
                k + "_lo": lo,
                k + "_hi": hi,
                k + "_n": count,
                k + "_checks": grid.n,
                k + "_pairs": grid.pairs,
            }
        )
    for name in ["code", "n", "checks"]:
        if record["scan_" + name] != record["fused_" + name]:
            raise AssertionError(record)
    for name in ["lo", "hi"]:
        a, b = record["scan_" + name], record["fused_" + name]
        assert a == b or abs(a - b) < 1.0e-10, record
    return record


def test():
    pin()
    rng = np.random.default_rng(116501)
    rows = []
    for i in range(720):
        occ = rng.uniform(size=(11, 17)) < 0.2
        size = [0.05, 0.5, 1.0, 1.5][i % 4]
        rot = rng.uniform(-3.2, 3.2)
        g = Grid(occ, size, [0.349, -0.35, rot], i % 3 == 0).setup()
        p = g.world(np.array([[5, 7]]))[0]
        c = rng.normal(size=(1 + i % 12, 6, 3)) * 0.02
        c[:, 0, :2] += p
        c[:, :, 2] *= 70
        t = rng.uniform(0.25, 2, size=len(c))
        name = ["rect", "circle", "L", "jackal", "U", "long"][i % 6]
        rows.append(compare(g, partition(name)[0], c, t, dict(id=i)))
    occ = np.zeros((7, 9), bool)
    occ[3, 5] = True
    g = Grid(occ, 1.0).setup()
    b = partition("rect")[0]
    for i in range(15):
        c = np.zeros((1, 6, 3))
        c[0, 0] = [5.0 - b[:, 0].max() - 0.09 - (i - 2) * 1.0e-9, 3.0, 0.0]
        c[0, 1, 1] = 1.0
        rows.append(compare(g, b, c, np.array([1.0]), dict(id=len(rows))))
    codes = collections.Counter(v["fused_code"] for v in rows)
    print(codes)
    assert all(k in codes for k in ("ok", "unresolved", "witness"))
    write(OUT / "fused_tests.csv", rows)


def regression():
    pin()
    archive = group(
        [r for r in read(OUT / "dual_full.csv") if int(r["success"])], "archive"
    )
    out = []
    for i, j in enumerate(old.spec()):
        path = OUT / "fused" / f"map_{i}.csv"
        if not path.exists():
            g, tasks = problems(j)
            cases = [
                (key(m), "input", coeff(sc[1], sc[2]), sc[2])
                for m, sc in tasks
                if sc is not None
            ]
            z = f"accepted_{i}.npz"
            with np.load(OUT / "dual_full" / z, allow_pickle=False) as data:
                for r in archive[z,]:
                    name = r["record"]
                    c, t = data[name + "_c"], data[name + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    cases.append((r["uid"], r["method"], c, t))
            if cases:
                write(
                    path,
                    [
                        compare(
                            g,
                            partition(j[2])[0],
                            c,
                            t,
                            dict(uid=u, method=k, dataset=j[0], map=j[1]),
                        )
                        for u, k, c, t in cases
                    ],
                )
        if path.exists():
            out += read(path)
    assert len(out) == 3050 + sum(map(len, archive.values()))
    write(OUT / "fused_checks.csv", out)
    for (key0,), a in group(out, "fused_code").items():
        print(
            key0,
            len(a),
            np.mean([float(z["scan_ms"]) for z in a]),
            np.mean([float(z["fused_ms"]) for z in a]),
        )


def measure(g, sc, name, k, cap):
    if k == "axial":
        return window(g, sc, name, "axial", cap)
    start = time.perf_counter()
    if k not in ("batch", "gate"):
        raise ValueError(k)
    bad = k == "gate" and screen(g, sc)[0]
    dt = (time.perf_counter() - start) * 1000
    if bad or dt >= cap:
        r, p = (
            dict(
                success=0,
                reason="gate_cut" if bad else "timeout",
                wrong=0,
                queries=0,
                steps=0,
                audit_ms=0.0,
            ),
            None,
        )
    else:
        r, p = window(g, sc, name, "axial", cap - dt, review=Fused)
    elapsed = (time.perf_counter() - start) * 1000
    r.update(ms=elapsed, over=max(0.0, elapsed - cap), pre_ms=dt)
    if elapsed > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def valid(g, sc, name, k, r, p):
    return audit_window(g, sc, name, "axial", r, p)


def run(split):
    methods = ["axial", "batch", "gate"]
    ext = {"population": 451} if split == "city" else {}
    paired11.compare(
        "batch_" + split,
        split,
        False,
        methods,
        35.0,
        116502,
        measure,
        valid,
        stamp={"common": "boundwindow/axial", "ablations": ["batch", "gate"]},
        **ext,
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "test":
            test()
        elif name == "regression":
            regression()
        else:
            run(name)
