"""Admissible bidirectional fine-grid disconnection, optional body-fixed marker."""

from stripe11 import *
from stripe11 import reference
from frozen_base import legacy
from trial11 import shapes

choose = ct.CDLL(str(OUT / "bi11.so")).twin11
choose.argtypes = [P, P, I, I, P]
choose.restype = I


def twin(s, ends, cap=20000, shift=False):
    x = arr(ends)
    a = np.zeros(8)
    if x.shape != (2, 3) or not np.isfinite(x).all():
        raise ValueError("endpoints")
    code = choose(s.handle, ptr(x), cap, int(shift), ptr(a))
    return code, dict(
        portal_code=code,
        ball=a[0],
        extent=a[1],
        portal_cells=int(a[2]),
        portal_edges=int(a[3]),
        portal_pairs=int(a[4]),
        portal_words=int(a[5]),
        origin_x=a[6],
        origin_y=a[7],
    )


class Bi(Fused):
    portal_screen = staticmethod(twin)


class Translated(Fused):
    portal_screen = staticmethod(functools.partial(twin, shift=True))


def test():
    pin()
    shapes()
    rng = np.random.default_rng(116801)
    rows = []
    for i in range(600):
        name = ["jackal", "U", "recess11", "L", "circle", "chisel11", "rect", "hook"][
            i % 8
        ]
        a = rng.random((40, 45)) < rng.uniform(0.02, 0.22)
        a[:12, :12] = False
        a[-12:, -12:] = False
        r = float(rng.choice([0.04, 0.08, 0.1, 0.15, 0.2, 0.25]))
        z = Grid(a, r, rng.normal(size=3), bool((i // 8) % 2)).setup()
        b = partition(name)[0]
        p = sh.Polygon(b)
        s = Solid(b, z, gate=1)
        q = np.c_[z.world(np.array([[7, 7], [32, 37]])), rng.normal(size=2)]
        for shift in (False, True):
            code, stats = twin(s, q, 5000, shift)
            marker = arr([stats["origin_x"], stats["origin_y"]])
            center = sh.Point(marker)
            if stats["ball"] > 0:
                assert (
                    p.contains(center)
                    and abs(p.boundary.distance(center) - stats["ball"]) < 2e-12
                )
            if code >= 0:
                alt = Solid(b - marker, z, gate=1)
                u = q.copy()
                for e in u:
                    e[:2] += old.rot(e[2]) @ marker
                assert (
                    np.max(abs(z.distances(b, q) - z.distances(b - marker, u))) < 1.0e-8
                )
                eq, _ = reference(alt, u, 5000)
                assert eq == code, (i, shift, eq, code, stats)
            rows.append(dict(i=i, name=name, shift=shift, **stats))
    print(
        "marker tests", len(rows), collections.Counter(x["portal_code"] for x in rows)
    )
    write(OUT / "bi_tests.csv", rows)


def verify():
    out = []
    for split, tag in [
        ("original", "boundwindow_original"),
        ("ros2", "boundwindow_ros2"),
    ]:
        old_success = {
            r["uid"] for r in read(OUT / (tag + ".csv")) if int(r["success"])
        }
        for i, g, items in dataset(split):
            if g.r > 0.5:
                continue
            for m, sc in items:
                if sc is None:
                    continue
                s = Solid(partition(sc[0])[0], g, gate=1)
                u = m["uid"]
                for key, routine in [
                    ("original", reference),
                    ("twin", twin),
                    ("shift", Translated.portal_screen),
                ]:
                    tic = now()
                    code, r = routine(s, sc[1][[0, -1]])
                    r.update(
                        ms=ms(tic),
                        uid=u,
                        ref=int(u in old_success),
                        dataset=m["dataset"],
                        method=key,
                    )
                    assert code != 0 or u not in old_success
                    out.append(r)
    write(OUT / "bi_checks.csv", out)
    for k, a in group(out, "dataset", "method").items():
        print(
            k,
            len(a),
            collections.Counter(r["portal_code"] for r in a),
            np.mean([r["ms"] for r in a]),
        )


def trial(g, sc, name, kind, cap):
    return window(
        g,
        sc,
        name,
        "axial",
        cap,
        review={"dense": Fused, "twin": Bi, "shift": Translated}[kind],
    )


def study(split):
    paired11.compare(
        "bi_" + split,
        split,
        False,
        ["dense", "twin", "shift"],
        35.0,
        116802,
        trial,
        more,
        stamp=dict(threshold=0.09, limit=20000),
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        elif k == "check":
            verify()
        else:
            study(k)
