"""11.76. Expand the spatial crop at constant yaw before spending on lifted angles."""

from shadow11 import *

engine = ct.CDLL(str(OUT / "flat11.so")).flat11
engine.argtypes = cellpath.argtypes
engine.restype = I


def search(s, q, cap, *, modes):
    p = np.empty((4096, 3))
    info = np.zeros(5)
    q = arr(q)
    assert q.shape[1:] == (3,) and np.isfinite(q).all()
    r = collections.Counter()
    started = now()
    code = -2
    for mode in modes:
        if mode & 1 and not np.all(q[[0, -1], 2] == s.origin[2]):
            continue
        left = cap - ms(started)
        if left <= 0:
            code = -1
            break
        info.fill(0)
        code = engine(
            s.handle,
            ptr(q),
            len(q),
            8,
            1.35,
            120000,
            0.001 * left,
            mode,
            ptr(p),
            len(p),
            ptr(info),
        )
        r.update(
            dict(
                zip(
                    [
                        "expanded",
                        "graph_edges",
                        "stencil_transitions",
                        "corner_fails",
                        "pricing",
                    ],
                    map(int, info),
                )
            )
        )
        r["searches"] += 1
        if mode & 1:
            r["flat_status"] = code
        if code > 1:
            assert np.allclose(p[[0, code - 1]], q[[0, -1]], atol=1.0e-11, rtol=0)
            r["flat_path"] = int(bool(mode & 1))
            return dict(r, found=code), p[:code].copy()
        if code == -1:
            break
    return dict(r, found=code), None


class Flat(Sweep):
    local_arcs = staticmethod(functools.partial(search, modes=(5, 4)))


class Wider(Sweep):
    local_arcs = staticmethod(functools.partial(search, modes=(7, 4)))


class Reduce(Sweep):
    local_arcs = staticmethod(functools.partial(search, modes=(4,)))


class WideOnly(Sweep):
    local_arcs = staticmethod(functools.partial(search, modes=(6,)))


STRATEGY = {
    "original": Sweep,
    "compress": Reduce,
    "expand": WideOnly,
    "fixed": Flat,
    "detour": Wider,
}


def trial_flat(g, sc, name, mode, cap):
    return window(g, sc, name, "axial", cap, review=STRATEGY[mode])


def study_flat(split, cap):
    ext = {"source": fine, "population": 72} if split == "fine" else {}
    tag = "flat_" + ("diag_" if cap > 35 else "") + split
    paired11.compare(
        tag,
        split,
        False,
        list(STRATEGY),
        cap,
        117602,
        trial_flat,
        more,
        stamp=dict(
            initial_k=1, lifted_k=8, limit=120000, baseline="original", main="detour"
        ),
        **ext
    )


def check_flat():
    pin()
    n = 0
    for i, g, items in fine():
        for m, sc in items:
            name, q, t, _ = sc
            s = Solid(partition(name)[0], g, gate=2)
            a, p = edges(s, q, 2000.0, 2, limit=120000)
            b, w = search(s, q, 2000.0, modes=(0,))
            assert a["found"] == b["found"] and (w is None or np.array_equal(w, p))
            c, v = search(s, q, 2000.0, modes=(7,))
            if v is not None:
                assert np.all(v[:, 2] == q[0, 2])
                # Segment interior poses on each of the variable-length shortcuts.
                poses = (
                    v[:-1, None, :]
                    + np.diff(v, axis=0)[:, None, :]
                    * np.linspace(0, 1, 33)[None, :, None]
                ).reshape(-1, 3)
                assert g.distances(s.body, poses).min() >= 0.09 - 1.0e-10
                n += 1
    print(
        "lift and no-modification control identical on all 72 generated cases, planar proposals checked",
        n,
    )


if __name__ == "__main__":
    for o in sys.argv[1:]:
        if o == "test":
            check_flat()
        else:
            study_flat(o.split(":")[0], 2500.0 if o.endswith(":diag") else 35.0)
