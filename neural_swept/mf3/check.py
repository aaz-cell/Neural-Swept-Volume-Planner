from opt3 import *
from scenarios import clear_ends


def test():
    rng = np.random.default_rng(801)
    errors = []
    for name in ["area", "guard", "p2", "p4", "p6", "p8", "p16"]:
        a = rng.uniform(-0.1, 0.05, (9, 24))
        a[:, 23] = np.arange(1, 10) / 45
        cost, f = aggregate(a, name)
        for i in range(len(a)):
            h = np.zeros_like(a)
            h[i, 0] = 1e-6
            errors.append(
                abs(
                    f[i]
                    - (aggregate(a + h, name)[0] - aggregate(a - h, name)[0]) / 2e-6
                )
            )
        a[:, 0] = 0.1
        assert aggregate(a, name)[0] == 0 and not aggregate(a, name)[1].any()
    assert max(errors) < 1e-6
    stats = []
    physical = 0
    lost = 0
    for file in inputs()[::4]:
        name, q, t, o = scene(file)
        op = Oracle(name, t)
        for rep in range(3):
            z = q.copy()
            z[1:3] += rng.normal(0, 0.02, (2, 3))
            if rep == 2:
                t = t * 1.03
                o = o[::-1].copy() + 0.01
            _, _, c = smooth((name, q, t, o), z)
            for phys in [0, 1]:
                v, _ = op.call(c, t, o, [0, phys, 0, 1, 0])
                for cache in [0, 1]:
                    u, m = op.call(c, t, o, [0, phys, cache, 0, 0])
                    assert len(v) == len(u), (file, len(v), len(u))
                    np.testing.assert_allclose(v[:, :18], u[:, :18], atol=1e-8)
                    for p in [2, 4, 6, 8, 16]:
                        h, g = aggregate(u, "p" + str(p))
                        h0, g0 = aggregate(v, "p" + str(p))
                        assert (
                            abs(h - h0) < 1e-9
                            and np.linalg.norm(g @ u[:, 9:15] - g0 @ v[:, 9:15]) < 1e-8
                        )
                    if phys:
                        physical += len(u)
                        lost += int((u[:, 4] < 0).sum())
                    stats.append(m)
    assert not lost
    print(
        "fd_max",
        max(errors),
        "comparisons",
        len(stats),
        "physical",
        physical,
        "nonouter",
        lost,
        "cache",
        sum(x[1] for x in stats),
    )


if __name__ == "__main__":
    test()
