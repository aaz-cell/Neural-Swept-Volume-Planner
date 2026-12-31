"""Negative certificates for untraversable whole-cell portals and route endpoints.
This standalone screen never supplies a positive certificate.
"""

from feasibility11 import *
from solid11 import Solid
from functools import lru_cache
from route11 import prepare


@lru_cache(None)
def cross_bound(name, r=1.0, ny=48, nt=240):
    # Two occupied r x r cells flanking one vacant cell at (3,3).
    # Enumerate the continuous transversal segment *and* all orientations.
    # The maximum of set distance is bounded even in penetration: use the
    # unsigned solid distance 0 there, never a negative escape cost.
    b = partition(name)[0]
    if not Polygon(b).contains(Point(0.0, 0.0)):
        return np.inf, None, None, None
    a = np.zeros((7, 7), bool)
    a[2, 3] = a[4, 3] = True
    g = Grid(a, r).setup()
    y, t = np.meshgrid(
        3 * r + (np.arange(ny) + 0.5) * r / ny, 2 * np.pi * np.arange(nt) / nt
    )
    q = np.c_[np.full(t.size, 3.5 * r), y.ravel(), t.ravel()]
    d = g.distances(b, q)
    direct = Solid(b, g).query(q, 2 * r)[:, 0].clip(min=0)
    assert abs(d - direct).max() < 1.0e-8
    slack = 0.5 * r / ny + np.linalg.norm(b, axis=1).max() * np.pi / nt + 1.0e-8
    return d.max() + slack, d.max(), slack, q[np.argmax(d)].tolist()


def split_graph(g):
    # Encode each cell by its negative half, central line and positive half.
    # A blocked central line cuts the two halves apart. At an occupied wall no
    # path through an open corner is possible with strictly positive clearance.
    a = np.pad(g.a, 1, constant_values=True)
    across = a[:-2, 1:-1] & a[2:, 1:-1] & ~g.a
    up = a[1:-1, :-2] & a[1:-1, 2:] & ~g.a
    b = (~g.a).repeat(3, 0).repeat(3, 1)
    b[:, 1::3] &= ~across.repeat(3, 0)
    b[1::3, :] &= ~up.repeat(3, 1)
    lab, n = label(b)

    def part(q):
        x = g.local(q[:, :2])[:, ::-1] / g.r
        i = np.floor(x).astype(int)
        j = 3 * i + np.sign(x - i - 0.5).astype(int) + 1
        if (j < 0).any() or (j >= lab.shape).any():
            raise ValueError("outside")
        ans = lab[tuple(j.T)]
        assert (ans > 0).all(), (x, j)
        return ans

    return part, int(across.sum() + up.sum()), n


def review():
    cases = []
    checks = []
    for name in sorted({j[2] for j in old.spec()}):
        if name == "jackal":
            continue
        upper, d, e, pose = cross_bound(name)
        checks.append(
            dict(
                name=name,
                upper=upper,
                sample=d,
                error=e,
                pose=pose,
                blocked=int(upper < SAFE),
            )
        )
        print(checks[-1])
    write(OUT / "portal_bounds.csv", checks)
    for j in old.spec():
        ds, f, name = j
        if ds == "barn" or (ds != "nav" and cross_bound(name)[0] >= SAFE):
            continue
        g, tasks = prepare(j)
        if ds == "nav":
            comp, _, n, k = optimistic(g, partition(name)[0], 8)
        else:
            assert g.r == 1.0 and not g.discs
            comp, k, n = split_graph(g)
        for (m, sc), task in zip(original(j), tasks):
            if m["front"] not in ("repair", "direct"):
                continue
            assert task[0] == m["id"]
            q = g.world(np.asarray(task[1:3]))
            a, b = comp(q)
            pair = dict(
                uid=key(m),
                dataset=ds,
                map=f,
                name=name,
                num_cuts=k,
                components=n,
                start=a,
                goal=b,
                blocked=int(a != b),
                repair=int(sc is not None),
            )
            if sc is not None:
                _, z, _, _ = sc
                if g.distances(partition(name)[0], z[[0, -1]]).min() >= SAFE:
                    a1, b1 = comp(z[[0, -1]])
                    pair.update(
                        local_blocked=int(a1 != b1), local_start=a1, local_end=b1
                    )
                else:
                    pair.update(local_endpoint=1)
            cases.append(pair)
    for d, g in group(cases, "dataset").items():
        print(
            d,
            len(g),
            sum(v["blocked"] for v in g),
            sum(v.get("local_blocked", 0) for v in g),
        )
    write(OUT / "route_topology.csv", cases)
    for tag, field in [
        ("route_front", "blocked"),
        ("route_original", "blocked"),
        ("regression", "local_blocked"),
        ("extra_original", "local_blocked"),
    ]:
        f = OUT / (tag + ".csv")
        if not f.exists():
            continue
        banned = {x["uid"] for x in cases if x.get(field)}
        positive = {x["uid"] for x in read(f) if x["success"] == "1"}
        assert not positive & banned, (tag, positive & banned)
    print("No certificate conflicts with observed successes.")


if __name__ == "__main__":
    review()
