from common4 import *

core = ct.CDLL(str(R4 / "core.so"))
core.init4.argtypes = [ptr]
core.init4.restype = ptr
for fn in [core.samples4, core.geom4]:
    fn.argtypes = [ptr, ct.c_int, arr, arr]
    fn.restype = None
core.spline4.argtypes = [ct.c_int, arr, arr, arr, arr, ptr, arr]
core.spline4.restype = None


@lru_cache(None)
def world(name):
    return core.init4(geo(name))


def spline(dt, bc, inner, jac=True):
    n = len(dt)
    assert (
        n >= 2 and bc.shape == (6, 3) and inner.shape == (n - 1, 3) and np.min(dt) > 0
    )
    c = np.empty((n, 6, 3))
    g = np.empty(4 * n - 2)
    J = np.empty((n, 6, n - 1)) if jac else None
    core.spline4(
        n,
        *[np.ascontiguousarray(a, float) for a in [dt, bc, inner]],
        c,
        J.ctypes.data if jac else None,
        g,
    )
    return c, J, g


def data(split):
    return dict(np.load(R4 / f"data{split}.npz"))


def generate():
    seen = set()
    for split in range(4):
        out = R4 / f"data{split}.npz"
        with np.load(OUT / f"data/split{split}.npz") as a:
            x = a["x"]
            _, idx = np.unique(x[:, :23], axis=0, return_index=True)
            info = a["info"][idx]
            y = a["y"][idx]
            x = np.ascontiguousarray(x[idx])
        ids = set(info[:, 2])
        assert not seen & ids
        seen.update(ids)
        if out.exists():
            continue
        f = np.empty((len(x), 43))
        for i, name in enumerate(NAMES):
            ix = info[:, 1] == i
            if ix.any():
                z = np.empty((sum(ix), 43))
                core.samples4(world(name), len(z), x[ix], z)
                f[ix] = z
        u = ((y[:, 18] - x[:, 19]) / (x[:, 20] - x[:, 19])).clip(0, 1)
        assert (f[:, 9:42].min(1) >= y[:, 14] - 1e-7).all()
        print(split, len(ids), len(x), int(sum(f[:, 42])), flush=True)
        with out.with_suffix(".tmp").open("wb") as w:
            np.savez(
                w,
                x=x,
                s=f[:, :9],
                curve=f[:, 9:42],
                ok=f[:, 42] > 0,
                d=y[:, 14],
                u=u,
                tied=y[:, 17] > 0,
                info=info,
                idx=idx,
            )
        out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    generate()
