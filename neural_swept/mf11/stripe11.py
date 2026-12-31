"""11.67. Skip empty grid strips during optimistic portal checks on fine grids."""

from fused11 import Fused
from integer11 import *
from portal11 import screen as reference
from solid11 import P, I, D, ct, ptr

access = ct.CDLL(str(OUT / "stripe11.so")).stripe11
access.argtypes = [P, P, I, P]
access.restype = I


def packed(s, ends, cap=20000):
    x = arr(ends)
    a = np.zeros(6)
    if x.shape != (2, 3) or not np.isfinite(x).all():
        raise ValueError("endpoints")
    code = access(s.handle, ptr(x), cap, ptr(a))
    return code, dict(
        portal_code=code,
        ball=a[0],
        extent=a[1],
        portal_cells=int(a[2]),
        portal_edges=int(a[3]),
        portal_pairs=int(a[4]),
        portal_words=int(a[5]),
    )


class Packed(Fused):
    portal_screen = staticmethod(packed)


def check(s, p, r, order, lim):
    for i in order:
        fun = [reference, packed][i]
        t = now()
        code, detail = fun(s, p, lim)
        dt = ms(t)
        prefix = ["dense", "packed"][i]
        r[prefix + "_ms"] = dt
        r.update({prefix + "_" + k: v for k, v in detail.items()})
    for k in ["portal_code", "portal_cells", "portal_edges", "ball", "extent"]:
        assert r["dense_" + k] == r["packed_" + k], r
    return r


def test(real=True):
    pin()
    rng = np.random.default_rng(116701)
    out = []
    for i in range(840):
        h, w = rng.integers(8, 112, size=2)
        g = Grid(
            rng.uniform(size=(h, w)) < rng.uniform(0.005, 0.25),
            rng.choice([0.01, 0.05, 0.09, 0.15, 0.25, 0.3, 0.5]),
            rng.normal(size=3),
            bool(i % 2),
        ).setup()
        name = ["circle", "jackal", "L", "long", "rect", "hook", "U"][i % 7]
        s = Solid(partition(name)[0], g, gate=1)
        z = rng.uniform([0, 0], [w, h], size=(2, 2))
        rot = g.origin[2]
        xy = (
            g.origin[:2]
            + z
            @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
            * g.r
        )
        p = np.c_[xy, rng.normal(size=2)]
        out.append(
            check(
                s,
                p,
                dict(dataset="synthetic", i=i),
                rng.permutation(2),
                int(rng.choice([20, 100, 10000])),
            )
        )
    if real:
        for split in ("original", "ros2"):
            for i, g, batch in dataset(split):
                if g.r > 0.5:
                    continue
                for m, sc in batch:
                    if sc is None:
                        continue
                    name = sc[0]
                    s = Solid(partition(name)[0], g, gate=1)
                    out.append(
                        check(
                            s,
                            sc[1][[0, -1]],
                            dict(uid=m["uid"], dataset=m["dataset"], i=i),
                            rng.permutation(2),
                            20000,
                        )
                    )
    write(OUT / ("stripe_tests.csv" if real else "stripe_random.csv"), out)
    for k, rows in group(out, "dataset").items():
        print(
            k,
            len(rows),
            collections.Counter(x["dense_portal_code"] for x in rows),
            *[np.mean([x[j + "_ms"] for x in rows]) for j in ("dense", "packed")],
            flush=True
        )


def execute(g, sc, name, kind, cap):
    return window(
        g, sc, name, "axial", cap, review={"dense": Fused, "packed": Packed}[kind]
    )


def more(g, sc, name, kind, r, p):
    audit_window(g, sc, name, "axial", r, p)


def run(split):
    paired11.compare(
        "stripe_" + split,
        split,
        False,
        ["dense", "packed"],
        35.0,
        116702,
        execute,
        more,
        stamp=dict(threshold=0.09, same_graph=True),
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        else:
            run(k)
