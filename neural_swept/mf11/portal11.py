"""Portal screen. A positive path in this optimistic graph never authorizes motion."""

from solid11 import *

test11 = ct.CDLL(str(OUT / "portal11.so")).portal11
test11.argtypes = [P, P, I, P]
test11.restype = I


def screen(s, ends, cap=20000):
    x = arr(ends)
    v = np.zeros(5)
    if x.shape != (2, 3) or not np.isfinite(x).all():
        raise ValueError("finite endpoint pair required")
    code = test11(s.handle, ptr(x), cap, ptr(v))
    return code, dict(
        portal_code=code,
        ball=v[0],
        extent=v[1],
        portal_cells=int(v[2]),
        portal_edges=int(v[3]),
        portal_pairs=int(v[4]),
    )


def test():
    import shapely as sh
    from feasibility11 import optimistic

    pin()
    rng = np.random.default_rng(1136001)
    rows = []
    for i in range(240):
        discs = i % 2 == 1
        a = rng.uniform(size=(31, 37)) < 0.1
        a[0] = a[-1] = True
        a[:, 0] = a[:, -1] = True
        a[1:12, 1:12] = False
        a[-12:-1, -12:-1] = False
        g = Grid(a, 0.17, [3.0, -1.0, rng.uniform(-np.pi, np.pi)], discs).setup()
        name = ["jackal", "circle", "asym", "rect", "long", "hook", "L", "U"][
            i // 2 % 8
        ]
        p = np.c_[g.world(np.array([[6, 6], [24, 30]])), rng.normal(size=2)]
        body = partition(name)[0]
        assert g.distances(body, p).min() >= SAFE
        s = Solid(body, g)
        code, v = screen(s, p)
        if code == -1:
            continue
        a = sh.Polygon(body)
        assert a.contains(sh.Point(0.0, 0.0))
        assert abs(a.boundary.distance(sh.Point(0.0, 0.0)) - v["ball"]) < 1.0e-10
        # An independent fine over-cover should normally agree. If optimistic
        # coarse labels still join, test finer bins. Failure to separate is not
        # evidence against a path. No bins can be used to authorize a success.
        f = 9 if g.discs else 8
        lab, _, _, _ = optimistic(g, body, f)
        u, w = lab(p)
        if code == 0 and u == w:
            lab, _, _, _ = optimistic(g, body, 25 if g.discs else 24)
            u, w = lab(p)
        rows.append(
            dict(
                trial=i, name=name, discs=int(discs), fine_disconnected=int(u != w), **v
            )
        )
    assert len(rows) > 100 and any(r["portal_code"] == 0 for r in rows)
    write(OUT / "portal_tests.csv", rows)
    print(
        "random",
        collections.Counter((r["portal_code"], r["fine_disconnected"]) for r in rows),
        flush=True,
    )
    g, data = load(("nav", 0, "circle"))
    s = Solid(partition("circle")[0], g)
    out = []
    for m, sc in data:
        at = time.perf_counter()
        c, v = screen(s, sc[1][[0, -1]])
        out.append(dict(uid=key(m), ms=1000 * (time.perf_counter() - at), **v))
    write(OUT / "portal_nav.csv", out)
    print(
        "nav",
        collections.Counter(x["portal_code"] for x in out),
        np.mean([x["ms"] for x in out]),
    )


if __name__ == "__main__":
    test()
