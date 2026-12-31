"""Negative certificates only. Conservatively over-approximate free centre positions."""

from protocol import *
from scipy.ndimage import distance_transform_edt, label
from shapely import Polygon, Point


def optimistic(g, body, f):
    # Use the body's inscribed disc at the kinematic origin, valid for every yaw.
    poly = Polygon(body)
    rad = (
        float(poly.boundary.distance(Point(0, 0))) if poly.covers(Point(0, 0)) else 0.0
    )
    # Restrict storage to a crop containing ALL unoccupied original cells.
    # Outside the crop the robot centre alone violates the safety distance.
    free = np.argwhere(~g.a)
    lo = np.maximum(free.min(0) - 2, 0)
    hi = free.max(0) + 3
    a = g.a[lo[0] : hi[0], lo[1] : hi[1]]
    h = g.r / f
    if g.discs:
        assert f % 2 == 1
        # A cylinder grid has gaps. Use all map cells, not the empty crop.
        lo = np.zeros(2, int)
        b = np.zeros(tuple(np.array(g.a.shape) * f), bool)
        b[f // 2 :: f, f // 2 :: f] = g.a
        upper = distance_transform_edt(~b) * h - 0.5 * g.r
    else:
        # Each occupied subpixel centre lies inside the actual closed obstacle.
        upper = distance_transform_edt(~a.repeat(f, 0).repeat(f, 1)) * h
    # Distance to that finite subset is 1-Lipschitz. Keep every cell that
    # could intersect the continuous feasible set, joining even corner contacts.
    mask = upper + np.sqrt(0.5) * h + 1e-8 >= SAFE + rad
    lab, n = label(mask, structure=np.ones((3, 3), int))

    def component(q):
        z = g.local(q[:, :2])[:, ::-1] / h - lo * f
        j = np.floor(z).astype(int)
        l = lab[tuple(j.T)]
        assert np.all(l > 0)
        return l

    return component, rad, n, int(mask.sum())


def nav():
    g, data = load(("nav", 0, "circle"))
    out = []
    for f in [1, 2, 4, 8, 12, 16]:
        comp, r, n, h = optimistic(g, partition("circle")[0], f)
        for m, sc in data:
            k = comp(sc[1][[0, -1]])
            out.append(
                dict(
                    uid=key(m),
                    f=f,
                    h=g.r / f,
                    radius=r,
                    components=n,
                    cells=h,
                    start=k[0],
                    goal=k[1],
                    disconnected=int(k[0] != k[1]),
                )
            )
        print("nav", f, r, n, sum(e["disconnected"] for e in out if e["f"] == f))
    write(OUT / "nav_topology.csv", out)


def barn(i):
    g, t = old.barn(i)
    body = partition("jackal")[0]
    comp, r, n, h = optimistic(g, body, 9)
    q = g.world(np.array(t[0][1:3]))
    if min(g.setup().distances(body, np.c_[q, [np.pi / 2] * 2])) < SAFE:
        return dict(map=i, endpoint=1)
    a, b = comp(q)
    return dict(
        map=i,
        endpoint=0,
        components=n,
        radius=r,
        start=a,
        goal=b,
        disconnected=int(a != b),
    )


if __name__ == "__main__":
    nav()
    v = parallel(barn, range(300), 5)
    write(OUT / "barn_topology.csv", v)
    print("barn disconnected", sum(x.get("disconnected", 0) for x in v))
