from strip11 import *

smooth = define("elastic11", None, P, P, P, P, I, D, D, D, I, P)


def refine(s, q, z, v, mode):
    z = arr(z.copy())
    q = arr(q)
    v = arr(v)
    assert (
        z.shape == q.shape
        and q.shape == (len(v), 3)
        and v.shape == (len(q), 2)
        and np.max(np.linalg.norm(v, axis=1)) <= 1 + 1e-10
    )
    info = np.empty(3)
    smooth(s.handle, ptr(q), ptr(v), ptr(z), len(q) - 1, 0.133, 5.0, 2.0, 48, ptr(info))
    return z, info


def propose(s, q, t, mode, stat, trace=None):
    v = normals(q)
    z, score = prior(s, q, "bandcoarse-2", stat)
    if mode == "elastic":
        y, info = refine(s, q, z, v, mode)
    elif mode == "polish":
        center = np.rint(
            ((z[:, :2] - q[:, :2]) * v).sum(1) * 9 / (s.radius * 2 + 0.52)
        ).astype(np.int32)
        y, info = project(s, q, v, np.ones(2 * len(t), np.uint8), rad=2, center=center)
    else:
        raise KeyError(mode)
    if trace is not None:
        trace[-1].update(raw_seed=z, refinement=info)
    return y


def test():
    from synthetic11 import synth

    rows = []
    for i in range(160):
        sc, m = synth("dev", i)
        n, q, t, o = sc
        s = Solid(partition(n)[0], dots=o, gate=1)
        v = normals(q)
        z, _ = prior(s, q, "bandcoarse-2", collections.Counter())
        r, info = refine(s, q, z, v, "elastic")

        def get(x):
            return s.query(np.vstack((x, (x[1:] + x[:-1]) * 0.5)), 0.133)[:, 0]

        diff = get(z) - get(r)
        assert np.max(diff) < 1e-8
        assert np.array_equal(z[[0, -1]], r[[0, -1]]) and info[1] <= info[0] + 1e-7
        rows.append([*info, diff.max()])
    print(
        "checked cost + pricing pose bounds",
        len(rows),
        "average cost",
        np.mean(rows, 0),
    )


if __name__ == "__main__":
    test()
