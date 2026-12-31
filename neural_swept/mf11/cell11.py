"""11.70. Whole-cell translation tests. Axial equality, diagonal sufficiency.
The stencils only propose paths. Final release is independent of this code.
"""

from stripe11 import *
from trial11 import shapes
from maps10 import rot
from lift11 import attempt

libc = ct.CDLL(str(OUT / "cell11.so"))
cellpath = libc.cell11
cellpath.argtypes = [P, P, I, I, D, I, D, I, P, I, P]
cellpath.restype = I
testfn = libc.cell_test11
testfn.argtypes = [P, I, P, I, P]
testfn.restype = I
directions = np.array(
    [(v, u) for u, v in zip([1, -1, 0, 0, 1, -1, 1, -1], [0, 0, 1, -1, 1, 1, -1, -1])]
)


def edges(scene, q, cap, mode, *, levels=8, limit=4000):
    if mode < 0:
        return attempt(scene, q, 1, 8, False, cap, maxloops=4000)
    p = np.empty((512, 3))
    info = np.zeros(9)
    q = arr(q)
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise ValueError("bad input")
    code = cellpath(
        scene.handle,
        ptr(q),
        len(q),
        levels,
        1.35,
        limit,
        cap * 0.001,
        mode,
        ptr(p),
        len(p),
        ptr(info),
    )
    labels = "expanded graph_edges vertex_checks stencil_transitions corner_fails diagonal_tests pricing mask_words stencil_builds".split()
    r = dict(zip(labels, map(int, info)), found=code)
    if code < 2:
        return r, None
    assert np.allclose(p[[0, code - 1]], q[[0, -1]], atol=1.0e-11, rtol=0)
    return r, p[:code].copy()


def check_sweep(body, p, delta, obs):
    start = p[:2] + body @ rot(p[2]).T
    sweeps = [sh.Polygon(start), sh.Polygon(start + delta)]
    for a, b in zip(start, np.roll(start, 1, axis=0)):
        sweeps.append(sh.MultiPoint([a, b, a + delta, b + delta]).convex_hull)
    return min(sh.distance(sweeps, obs))


def test():
    pin()
    shapes()
    rng = np.random.default_rng(117001)
    values = []
    box = sh.box(0, 0, 1, 1)
    pt = sh.Point(-0.2, 0.5)
    end = sh.Point(0.5, -0.2)
    assert (
        pt.distance(box) > 0.09
        and end.distance(box) > 0.09
        and box.intersects(sh.LineString([pt, end]))
    )
    for i in range(40):
        name = ["rect", "chisel11", "recess11", "L", "U"][i % 5]
        body = partition(name)[0]
        r = [0.05, 0.15, 0.3, 1.0][i // 10]
        # Single random whole-cell obstacle and a randomly translated,
        # rotated large map. Keep each pose well away from its walls.
        a = np.zeros((215, 241), bool)
        a[105, 118] = True
        g = Grid(a, r, rng.normal(size=3)).setup()
        z = Solid(body, g, gate=1)
        extent = int(np.ceil((np.linalg.norm(body, axis=1).max() + SAFE) / r)) + 1
        b = rng.integers(-extent, extent + 1, (160, 2)) + [105, 118]
        k = [8, 12, 16, 24][i % 4]
        a = rng.integers(0, k, len(b))
        d = rng.integers(0, 8, len(b))
        cases = np.ascontiguousarray(np.c_[b, a, d], np.int32)
        out = np.zeros((len(b), 3), np.int32)
        assert testfn(z.handle, k, ptr(cases), len(b), ptr(out)) == 1
        base = np.c_[g.world(b), g.origin[-1] + 2 * np.pi * a / k]
        move = directions[d]
        four = np.stack(
            [
                base,
                np.c_[g.world(b + move), base[:, 2]],
                np.c_[g.world(b + move * [1, 0]), base[:, 2]],
                np.c_[g.world(b + move * [0, 1]), base[:, 2]],
            ]
        )
        dist = g.distances(body, four.reshape(-1, 3)).reshape(4, -1)
        close = dist.min(axis=0)
        assert not np.any((out[:, 0] > 0) & (close < SAFE - 1.0e-10))
        assert not np.any((out[:, 0] == 0) & (close > SAFE + 3.0e-8))
        sub = np.c_[r * (b[:, ::-1] - [118, 105]), a * 2 * np.pi / k]
        obs = sh.box(-r / 2, -r / 2, r / 2, r / 2)
        for j, p in enumerate(sub):
            exact = check_sweep(body, p, r * move[j, ::-1], obs)
            assert close[j] <= exact + 1.0e-10
            if d[j] < 4:
                assert abs(close[j] - exact) < 1.0e-10, (
                    i,
                    j,
                    b[j],
                    p,
                    d[j],
                    close[j],
                    exact,
                    body,
                    dist[:, j],
                )
            if exact < SAFE - 1.0e-10:
                assert not out[j].any(), (i, j, exact, out[j])
            values.append(
                dict(
                    i=i,
                    name=name,
                    pitch=r,
                    j=j,
                    dir=d[j],
                    exact=exact,
                    corner=close[j],
                    pair_min=dist[:2, j].min(),
                    mask=int(out[j, 0]),
                    axis=int(out[j, 1]),
                    raster=int(out[j, 2]),
                )
            )
    write(OUT / "cell_tests.csv", values)
    print("swept polygons", len(values))
    for typ in ("axis", "diagonal"):
        keep = [r for r in values if (typ == "axis") == (r["dir"] < 4)]
        print(
            typ,
            len(keep),
            sum(r["pair_min"] >= SAFE and r["exact"] < SAFE - 1.0e-10 for r in keep),
            sum(r["mask"] for r in keep),
            sum(r["exact"] >= SAFE + 1.0e-7 and not r["mask"] for r in keep),
        )


class Normal(Fused):
    local_arcs = staticmethod(functools.partial(edges, mode=-1))


class Raster(Fused):
    local_arcs = staticmethod(functools.partial(edges, mode=0))


class Corners(Fused):
    local_arcs = staticmethod(functools.partial(edges, mode=1))


class Hybrid(Fused):
    local_arcs = staticmethod(functools.partial(edges, mode=2))


METHODS = {
    "phase2": Fused,
    "phase1": Normal,
    "raster": Raster,
    "corners": Corners,
    "hybrid": Hybrid,
}


def fine():
    # Procedural offset doors, fixed before trial. These are diagnostic
    # tasks with an unperturbed path through the centre, never ROS data.
    shapes()
    for i in range(24):
        rng = np.random.default_rng(117002 + i)
        occ = np.zeros((120, 160), bool)
        for j in range(2):
            x = 52 + 54 * j
            center = 60 + (1 if j == i % 2 else -1) * rng.integers(10, 32)
            width = rng.integers(22, 39)
            occ[:, x : x + 4] = True
            start = center - width // 2
            occ[start : start + width, x : x + 4] = False
        g = Grid(occ, 0.05).setup()
        items = []
        for k, name in enumerate(["rect", "chisel11", "recess11"]):
            uid = f"fine-{i:03}-{k:02}"
            q = np.linspace([1.0, 3.0, 0.0], [7.0, 3.0, 0.0], 10)
            t = np.full(len(q) - 1, 2.50)
            job = (name, q, t, np.empty((0, 2)))
            meta = dict(
                uid=uid,
                id=k,
                name=name,
                dataset="procedural",
                map=f"door-{i}",
                front="fit",
            )
            items.append((meta, job))
        yield i, g, items


def measure(g, sc, name, kind, cap):
    return window(g, sc, name, "axial", cap, review=METHODS[kind])


def study(split, cap):
    assert split in ("ros2", "fine")
    opts = {"source": fine, "population": 72} if split == "fine" else {}
    tag = ("cell_" if cap == 35.0 else "cell_diag_") + split
    paired11.compare(
        tag,
        split,
        False,
        list(METHODS),
        cap,
        117003,
        measure,
        more,
        stamp=dict(threshold=0.09, max_expansions=4000, angles=8, weight=1.35),
        **opts,
    )
    for (name,), rows in group(read(OUT / (tag + ".csv")), "method").items():
        active = [r for r in rows if int(r.get("repair_front") or 0)]

        def mean(key):
            return np.mean([float(r.get(key) or 0) for r in active]) if active else None

        print(
            name,
            len(active),
            sum(int(r["success"]) for r in active),
            *[
                mean(k)
                for k in (
                    "front_ms",
                    "expanded",
                    "pricing",
                    "graph_edges",
                    "corner_fails",
                )
            ],
        )


if __name__ == "__main__":
    for opt in sys.argv[1:]:
        if opt == "test":
            test()
        elif opt.endswith(":diag"):
            study(opt[:-5], 2500.0)
        else:
            study(opt, 35.0)
