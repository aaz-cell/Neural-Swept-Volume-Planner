from online9 import *
import ctypes as ct

f = ct.CDLL(str(O / "encode9.so")).encode9
f.argtypes = (
    [ct.c_int] * 4
    + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 5
    + [ct.c_double] * 4
    + [np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")]
)


def fused(st):
    n, q, t, o = st.sc
    a = st.a
    g = st.l.grad(a)
    if (
        a.shape[1] != 23
        or st.c.shape != (len(t), 6, 3)
        or o.shape[1:] != (2,)
        or t.ndim != 1
        or g.shape != (len(a), len(st.l.ids) * 3)
    ):
        raise ValueError("ABI mismatch")
    z = np.empty(61, "f")
    rc = f(
        len(a),
        len(t),
        len(o),
        g.shape[1],
        np.ascontiguousarray(a),
        st.c,
        t,
        np.ascontiguousarray(o),
        g,
        st.R,
        *np.ptp(partition(n)[0], axis=0),
        st.lin[2].max(),
        z
    )
    if rc:
        raise ValueError(rc)
    return z


def native_pick(st, s, seed):
    t = now()
    x = fused(st)
    s["features"] += elapsed(t)
    t = now()
    order = select(infer(weights8(seed), x, head=1), "M8", 35)
    s["inference"] += elapsed(t)
    return tuple(map(int, order[:2]))


if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    weights8(801)
    rows = []
    for k in range(2):
        solve(scene("ID", k, 29000000)[0], 22)
    for sp, k in it.product(counts, range(35)):
        sc, m = scene(sp, k, 30000000)
        st = begin(sc, Counter())
        diff = 0.0
        if vio(st.a):
            old = encode(*compact(st))
            diff = float(abs(old - fused(st)).max())
            assert diff < 1e-5 and pick(st, 7, Counter(), 801) == native_pick(
                st, Counter(), 801
            ), (sp, k, diff)
        for sel in np.random.default_rng(m["seed"]).permutation([7, 22, 1, 13]):
            r, _ = solve(sc, sel)
            rows.append(dict(**m, **r, error=diff))
    write("native", rows)
