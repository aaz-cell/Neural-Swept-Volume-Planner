"""11.63. Test a query-local sufficient certificate for refusing closed portals."""

from integer11 import *
from solid11 import P, I, D, ct, ptr

_native = ct.CDLL(str(OUT / "door11.so"))
_slice = _native.slice11
_slice.argtypes = [P, I, P, I, I, D, P, D, P]
_slice.restype = I
spec = dict(
    bins=64, subdivide=4, ceiling=1.26, paired=["axial", "cut"], seed=116301, cap=35.0
)


def barrier(g, b, ends, duration):
    if g.discs or np.any(np.asarray(g.origin) != 0.0) or g.a.dtype != np.bool_:
        return False, 0, 0.0, 0
    o = np.ascontiguousarray(g.a.view(np.uint8))
    e = arr(ends)
    b = arr(b)
    if o.ndim != 2 or e.shape != (2, 2) or b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("shape")
    z = np.zeros(3, dtype=np.int64)
    flag = _slice(ptr(b), len(b), ptr(o), *o.shape, g.r, ptr(e), duration, ptr(z))
    return flag == 1, int(z[0]), z[1] / 2**40, int(z[2])


def test():
    from portal_negative11 import split_graph, cross_bound

    rng = np.random.default_rng(spec["seed"])
    b = arr(partition("L")[0])
    assert cross_bound("L")[0] < SAFE
    a = np.zeros((7, 12), bool)
    a[:, 5] = True
    a[4, 5] = False
    g = Grid(a, 1.0).setup()
    e = arr([[2.0, 3.0], [8.1, 5.0]])
    bad, valid, span, walk = barrier(g, b, e, 0.0)
    assert bad and valid and span > 0.82 and walk > 0
    for name in ("rect", "circle", "long", "U"):
        assert not barrier(g, partition(name)[0], e, 0.0)[0]
    assert not barrier(Grid(a, 1.1).setup(), b, e, 0.0)[0]
    a[3, 5] = False
    assert not barrier(Grid(a, 1.0).setup(), b, e, 0.0)[0]
    trials = 0
    rejects = 0
    for i in range(80):
        a = rng.random((42, 51)) < rng.uniform(0.1, 0.6)
        g = Grid(a, 1.0).setup()
        part, *_ = split_graph(g)
        opt = np.argwhere(~a)[:, ::-1]
        p = opt[rng.integers(0, len(opt), size=(32, 2))] + rng.uniform(
            0.01, 0.99, (32, 2, 2)
        )
        for e in p:
            # Endpoints avoid any quadrant or cut ambiguity.
            if (abs(e % 1 - 0.5) < 1.0e-6).any():
                continue
            v, w = part(e)
            flag, possible, gap, cost = barrier(g, b, e, 0.0)
            assert possible and flag == (v != w)
            rejects += flag
            trials += 1
    print("BFS checks", trials, "disconnected", rejects, "L bound", span)
    dump(
        OUT / "door_test.json",
        dict(cases=trials, rejections=rejects, span=span, disagreements=0),
    )


def screen(g, sc):
    return barrier(
        g, partition(sc[0])[0], np.asarray(sc[1])[[0, -1], :2], float(np.sum(sc[2]))
    )


def verify():
    records = {r["uid"]: r["outcome"] for r in read(OUT / "closure.csv")}
    items = []
    for i, g, batch in dataset("original"):
        for m, sc in batch:
            if sc is None:
                continue
            t = now()
            bad, active, gap, effort = screen(g, sc)
            dt = ms(t)
            label = records[m["uid"]]
            if bad and label == "feasible":
                raise AssertionError(m["uid"])
            items.append(
                dict(
                    uid=m["uid"],
                    dataset=m["dataset"],
                    reason=label,
                    cut=int(bad),
                    span=gap,
                    active=active,
                    work=effort,
                    slice_ms=dt,
                )
            )
    assert len(items) == len(records) == 3050
    print(
        "cover",
        collections.Counter(r["reason"] for r in items if r["cut"]),
        np.mean([r["slice_ms"] for r in items]),
    )
    write(OUT / "door_checks.csv", items)


def timed_gate(g, sc, name, kind, cap):
    if kind == "axial":
        return window(g, sc, name, "axial", cap)
    if kind != "cut":
        raise ValueError(kind)
    start = now()
    bad, active, gap, effort = screen(g, sc)
    dt = ms(start)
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
        r, p = window(g, sc, name, "axial", cap - dt)
    r.update(slice_ms=dt, slice_span=gap, slice_work=effort, slice_active=active)
    total = ms(start)
    r.update(ms=total, over=max(0.0, total - cap))
    if total > cap:
        r.update(success=0, reason="timeout")
        p = None
    return r, p


def replay_gate(g, sc, name, kind, r, p):
    return audit_window(g, sc, name, "axial", r, p)


def study(split):
    paired11.compare(
        "door_" + split,
        split,
        False,
        spec["paired"],
        spec["cap"],
        spec["seed"],
        timed_gate,
        replay_gate,
        stamp=spec,
    )


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        elif op == "verify":
            verify()
        else:
            study(op)
