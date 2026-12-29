from learn8 import *
from regions2 import SHAPES

sizes = dict(
    ID=1000,
    hard=1000,
    Shape=300,
    Topology=500,
    Length=300,
    Density=300,
    Conflict=500,
    Combined=500,
    Scale=100,
    Polygon=100,
    Repeat=300,
)


def register(name, p):
    if name in SHAPES:
        return
    poly = sh.Polygon(p)
    assert poly.is_valid and poly.exterior.is_ccw and poly.area > 1e-4
    x = sh.get_coordinates(
        sh.line_interpolate_point(poly.exterior, np.arange(256) / 256, normalized=True)
    )
    c = [x[0]]
    for _ in range(7):
        c.append(x[np.linalg.norm(x[:, None] - c, axis=2).min(1).argmax()])
    SHAPES[name] = (p, np.c_[c, np.zeros(8)])
    partition(name)
    test = np.random.default_rng(87).uniform(-0.9, 0.9, (64, 2))
    pts = sh.points(test)
    exact = sh.distance(poly.boundary, pts) * np.where(sh.contains(poly, pts), -1, 1)
    z = np.zeros((6, 3))
    actual = [native.witness6(world(name), z, 1.0, 0.0, pt) for pt in test]
    assert np.max(abs(actual - exact)) < 1e-7


def scene8(sp, k):
    seed = 9100000 + 100000 * list(sizes).index(sp) + k
    if sp in ["hard", "Repeat", "Conflict"]:
        kind = [4, 10, 13][k % 3] if sp == "Conflict" else k % 15 + 1
        sc, ref, m = known(seed, kind)
        if sp == "Conflict":
            # Require actual multiple dangerous normals, no filtering by solver outcomes.
            for h in range(50):
                a = begin(sc, Counter()).a
                nn = a[a[:, 8] < 0.09, 11:13]
                if len(nn) > 1 and np.min(nn @ nn.T) < -0.2:
                    break
                seed += 1000
                sc, ref, m = known(seed, kind)
            m["opposing"] = int(len(nn) > 1 and np.min(nn @ nn.T) < -0.2)
        m.update(split=sp, id=k, seed=seed)
    else:
        key = "ID" if sp in ["Scale", "Polygon"] else sp
        oldbase = bases[key]
        bases[key] = seed - k
        try:
            sc, m, ref = scene7(key, k)
        finally:
            bases[key] = oldbase
        if sp in ["Scale", "Polygon"]:
            name, q, t, o = sc
            rng = np.random.default_rng(seed)
            if sp == "Scale":
                p = partition(name)[0] * rng.uniform(0.6, 1.5)
                if not sh.Polygon(p).exterior.is_ccw:
                    p = p[::-1].copy()
            else:
                n = rng.integers(7, 32)
                a = np.arange(n) * 2 * np.pi / n
                p = np.c_[
                    np.cos(a) * rng.uniform(0.32, 0.78),
                    np.sin(a) * rng.uniform(0.2, 0.55),
                ]
                if k % 2:
                    p *= rng.uniform(0.43, 1, (n, 1))
            name = f"{sp}{k}"
            register(name, p)
            sc = name, q, t, o
            endpoint = (
                gate5(
                    name,
                    np.ascontiguousarray(
                        np.pad(q[[0, -1], None], ((0, 0), (0, 5), (0, 0)))
                    ),
                    np.ones(2),
                    o,
                )[:, 0].min()
                < 0.09
            )
            m.update(name=name, split=sp, status="endpoint" if endpoint else "unknown")
            ref = None
    return sc, m, ref
