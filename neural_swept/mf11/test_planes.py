from solid11 import *
from hull11 import audit_hulls


def test11():
    rng = np.random.default_rng(114068)
    rows = []
    for name in ["rect", "circle", "L", "hook", "U", "asym", "long", "jackal"]:
        b = partition(name)[0]
        for disc in [False, True]:
            grid = Grid(
                rng.uniform(size=(30, 32)) < 0.05, 0.41, [1.2, -1.5, 0.65], disc
            ).setup()
            s = Solid(b, grid, gate=2)
            n = 700
            q = np.c_[
                grid.world(rng.uniform([1, 1], [28, 30], (n, 2))),
                rng.uniform(-np.pi, np.pi, n),
            ]
            # Random quintics including multi-turn and nearly static cases.
            c = np.zeros((n, 6, 3))
            c[:, 0] = q
            c[:, 1:] = rng.normal(size=(n, 5, 3)) * [0.24, 0.24, 0.34]
            c[: n // 3, 1:, 2] *= 6
            c[n // 3 : 2 * n // 3, 1:] *= 0.15
            t = np.ones(n)
            ok = s.check(c, t, all_segments=True)[3]
            accepted = ok == 1
            pending = 0
            for j in range(0, int(accepted.sum()), 24):
                a = c[accepted][j : j + 24]
                ts = np.ones(len(a))
                state = certify(grid, b, a, ts, 14)[0]
                if state == "unresolved":
                    for k in range(len(a)):
                        if (
                            certify(grid, b, a[k : k + 1], ts[:1], 14)[0]
                            == "unresolved"
                        ):
                            pending += 1
                            s2 = certify(grid, b, a[k : k + 1], ts[:1], 20)
                            print(
                                "test-only deeper crosscheck",
                                name,
                                disc,
                                j + k,
                                s2,
                                flush=True,
                            )
                            assert s2[0] == "ok", s2
                else:
                    assert state == "ok", (state, name, disc)
            for j in np.where(ok == 0)[0][:20]:
                code, w, _, _ = s.check(c[j : j + 1], np.ones(1))
                d = grid.distances(b, (basis(w[TIME]) @ c[j])[None])[0]
                assert code == 0 and d < SAFE and w[L] <= w[TIME] <= w[H]
            rows.append(
                dict(
                    shape=name,
                    cylinders=disc,
                    pending14=pending,
                    accepted=int(accepted.sum()),
                    rejected=int((ok == 0).sum()),
                    unknown=int((ok < 0).sum()),
                    n=n,
                )
            )
    e = np.zeros((1, 6, 3))
    e[0, 0] = [0.0, 0.0, -np.pi / 2]
    e[0, 1, 2] = np.pi
    s = Solid(partition("long")[0], dots=[[0.6, 0]], gate=2)
    assert s.check(e, np.ones(1))[0] == 0
    write(OUT / "planes_checks.csv", rows)
    print(
        {k: sum(v[k] for v in rows) for k in ("n", "accepted", "rejected", "unknown")}
    )


if __name__ == "__main__":
    test11()
