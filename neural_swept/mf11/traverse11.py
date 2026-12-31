"""11.71. Test the corner criterion on complete paths. No MF10 window changes."""

from wave11 import evaluate, iterator, paired11, audit_route, raster11
from cell11 import (
    fine,
    ct,
    I,
    P,
    D,
    ptr,
    Solid,
    partition,
    OUT,
    arr,
    pin,
    np,
    sys,
    write,
    sh,
    collections,
)

travel = ct.CDLL(str(OUT / "traverse11.so")).traverse11
travel.argtypes = raster11.search.argtypes
travel.restype = I


def choose(mode):
    def query(s, a, b, c, d, k, yaw, skip, p, n, cap, info):
        return travel(s, a, b, c, d, k, yaw, mode, p, n, cap, info)

    return query


METHODS = {
    "raster": raster11.search,
    "symmetry": choose(0),
    "corners": choose(1),
    "hybrid": choose(2),
}


def measure(g, task, name, kind, cap):
    return evaluate(g, task, name, "hybrid", cap, fine_search=METHODS[kind])


def test():
    pin()
    from maps10 import rot

    counts = collections.Counter()
    rows = []
    for i, g, items in fine():
        for meta, sc in items:
            name, q, t, _ = sc
            body = partition(name)[0]
            s = Solid(body, g, gate=2)
            start, end = g.index(q[[0, -1], :2])
            for k in (1, 8):
                paths = []
                for m, fn in METHODS.items():
                    mem = np.empty((8192, 3))
                    info = np.zeros(5)
                    code = fn(
                        s.handle,
                        *start,
                        *end,
                        k,
                        g.origin[-1],
                        0,
                        ptr(mem),
                        len(mem),
                        4.0,
                        ptr(info)
                    )
                    assert code >= 0
                    p = mem[:code][::-1]
                    if code > 0:
                        assert (
                            np.max(abs(p[[0, -1], :2] - g.world([start, end]))) < 1.0e-8
                        )
                        # Independent GEOS spot checks supplement final continuous checks.
                        assert g.distances(body, p).min() >= 0.09 - 1.0e-10
                    paths.append(p.copy())
                    counts[m] += int(code > 0)
                    rows.append(
                        dict(
                            uid=meta["uid"],
                            k=k,
                            method=m,
                            n=code,
                            expanded=int(info[0]),
                            cells=int(info[3]),
                        )
                    )
                assert np.array_equal(paths[0], paths[1])
                assert len(paths[2]) == 0 or len(paths[3]) > 0
                assert len(paths[3]) == 0 or len(paths[0]) > 0
    write(OUT / "traverse_tests.csv", rows)
    print(len(rows), "full searches on generated doors", counts)


def run():
    paired11.compare(
        "traverse_ros2",
        "ros2",
        True,
        list(METHODS),
        500.0,
        117101,
        measure,
        audit_route,
        stamp=dict(gate=0.09, angles=[1, 16], corner_mode="axial and square"),
        source=lambda: iterator("ros2"),
        population=339,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "test":
            test()
        elif k == "ros2":
            run()
        else:
            raise ValueError(k)
