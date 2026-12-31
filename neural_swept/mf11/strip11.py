from solid11 import *

native_strip = define("lazy11", I, P, P, P, I, I, D, D, D, I, P, P, P, P)


def normals(q, style="axis"):
    x = q[:, :2]
    if style == "axis":
        v = x[-1] - x[0]
        if v @ v > 1e-12:
            return np.tile(np.array([-v[1], v[0]]) / np.linalg.norm(v), (len(q), 1))
    v = np.gradient(x, axis=0)
    r = np.linalg.norm(v, axis=1)
    v[r < 1e-6] = np.c_[np.cos(q[r < 1e-6, 2]), np.sin(q[r < 1e-6, 2])]
    v = v / np.maximum(1e-6, np.linalg.norm(v, axis=1))[:, None]
    return arr(np.c_[-v[:, 1], v[:, 0]])


def project(s, q, dir_, mask, mode=0, rad=9, target=0.133, bend=3.0, center=None):
    q = arr(q)
    dir_ = arr(dir_)
    n = len(q) - 1
    assert (
        dir_.shape == (n + 1, 2)
        and q.shape == (n + 1, 3)
        and n > 1
        and mask.dtype == np.uint8
        and mask.shape == (2 * n,)
        and mask.flags.c_contiguous
        and 0 < rad <= 40
    )
    z = np.empty_like(q)
    info = np.zeros(3)
    if center is not None:
        center = np.ascontiguousarray(center, np.int32)
        assert (
            center.shape == (n + 1,)
            and np.max(abs(center)) <= 9
            and center[0] == center[-1] == 0
        )
    rc = native_strip(
        s.handle,
        ptr(q),
        ptr(dir_),
        n,
        rad,
        (2 * s.radius + 0.52) / (rad if center is None else 9),
        target,
        bend,
        mode,
        ptr(mask),
        ptr(z),
        ptr(info),
        None if center is None else ptr(center),
    )
    if rc < 0:
        raise ArithmeticError("chain")
    return z, info


def oracle(s, q, dir_, rad=9):
    mask = np.zeros(2 * (len(q) - 1), np.uint8)
    z, info = project(s, q, dir_, mask, 4, rad)
    return mask, z, info


def prior(s, q, k, stats, rad=9):
    n = len(q) - 1
    v = normals(q)
    mask = np.zeros(2 * n, np.uint8)
    if k.startswith("band"):
        label, width = k.split("-")
        w = int(width)
        h = (2 * s.radius + 0.52) / 9
        center = np.zeros(len(q), dtype=np.int32)
        if label == "bandoracle":
            tic = time.perf_counter()
            a = s.counts()
            seed, info = project(s, q, v, np.ones(2 * n, np.uint8))
            center = np.rint(((seed[:, :2] - q[:, :2]) * v).sum(1) / h).astype(np.int32)
            stats["oracle_ms"] += (time.perf_counter() - tic) * 1000
            stats["oracle_pairs"] += s.counts()["pairs"] - a["pairs"]
        elif label == "bandrand":
            center[1:-1] = np.random.default_rng(2103 + n).integers(-2, 3, n - 1)
        elif label == "bandhand":
            rows = s.query(q, 0.135)
            vanish = (rows[:, 2:4] * v).sum(1)
            center = (
                np.rint(
                    (
                        (0.135 - rows[:, 0])
                        * np.sign(vanish)
                        / np.maximum(0.5, abs(vanish))
                    )
                    / h
                )
                .clip(-9, 9)
                .astype(np.int32)
            )
            center[[0, -1]] = 0
        elif label == "bandcoarse":
            center = None
        elif label != "bandzero":
            raise ValueError(label)
        mask[:] = 1
        z, info = project(s, q, v, mask, 0, w, center=center)
        stats["passes"] += info[1]
        stats["touched"] += info[2]
        return z, info[0]
    mode = dict(
        risk=1, near=2, wide=3, lazy=4, full=0, sparse=0, random=0, hindsight=0
    )[k]
    if k == "full":
        mask[:] = 1
    if k == "sparse":
        mask[::2] = 1
    if k == "random":
        mask[:] = np.random.default_rng(183 + n).uniform(size=len(mask)) < 0.35
    if k == "hindsight":
        start = time.perf_counter()
        a = s.counts()
        mask, _, _ = oracle(s, q, v, rad)
        stats["oracle_ms"] += (time.perf_counter() - start) * 1e3
        stats["oracle_pairs"] += s.counts()["pairs"] - a["pairs"]
    z, info = project(s, q, v, mask, mode, rad)
    stats["passes"] += info[1]
    stats["touched"] += info[2]
    return z, info[0]


def test():
    from synthetic11 import synth

    results = []
    for i in range(120):
        sc, m = synth("oracle", i)
        n, q, t, o = sc
        s = Solid(partition(n)[0], dots=o, gate=1)
        v = normals(q)
        mask, z, x = oracle(s, q, v)
        full, info = project(s, q, v, np.ones(2 * len(t), np.uint8))
        assert abs(x[0] - info[0]) < 1.0e-7
        z1, y = project(s, q, v, mask)
        assert abs(x[0] - y[0]) < 1.0e-7
        results.append((info[2], x[2], x[1]))
    print("mean section counts, lazy, passes", np.mean(results, 0))


if __name__ == "__main__":
    test()
