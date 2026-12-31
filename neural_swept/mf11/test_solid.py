from solid11 import *
from block import joints


def run():
    rng = np.random.default_rng(1105)
    results = []
    for discs in [False, True]:
        for name in ["rect", "circle", "L", "hook", "U", "asym", "long", "jackal"]:
            grid = Grid(
                rng.uniform(size=(12, 14)) < 0.085, 0.48, [0.8, -0.1, 0.3], discs
            ).setup()
            body = partition(name)[0]
            s = Solid(body, grid)
            p = np.c_[
                grid.world(rng.random((1200, 2)) * [11, 13]), rng.uniform(-6, 7, 1200)
            ]
            d = grid.distances(body, p)
            z = s.query(p, 3.0)
            err = abs(d.clip(0) - z[:, DIST].clip(0)).max()
            assert err < 1e-10 and np.all((d >= SAFE) == (z[:, DIST] >= SAFE)), (
                name,
                err,
            )
            eps = 1e-6
            u = z[:, [NX, NY, YAW]]
            forward = np.array(
                [
                    (s.query(p + e, 3.0)[:, DIST] - z[:, DIST]) / eps
                    for e in np.eye(3) * eps
                ]
            ).T
            backward = np.array(
                [
                    (z[:, DIST] - s.query(p - e, 3.0)[:, DIST]) / eps
                    for e in np.eye(3) * eps
                ]
            ).T
            good = (z[:, ENTITY] != -10) & (abs(forward - backward).max(1) < 2e-5)
            grad = abs((0.5 * (forward + backward) - u)[good]).max()
            assert grad < 5e-5, (name, grad)
            i = np.where((z[:, DIST] < -1e-6) & (z[:, ENTITY] >= 0))[0]
            # Any separating projection is meaningful for one cell. Inside a nonconvex
            # body a disc may hit a second lobe, so test only infinitesimal descent there.
            if not discs:
                for j in i[:40]:
                    q = p[j].copy()
                    q[:2] += u[j, :2] * (-z[j, DIST] + 0.01)
                    assert s.query(q, 3, only=int(z[j, ENTITY]))[0, 0] > 0
            results.append(
                dict(
                    shape=name,
                    discs=int(discs),
                    tested=len(p),
                    separated=int((d > 0).sum()),
                    smooth=int(good.sum()),
                    error=err,
                    grad=grad,
                )
            )
    b = partition("long")[0]
    s = Solid(b, dots=[[0.56, 0]])
    # Both endpoints clear, pure half turn sweeps obstacle at t=0.5.
    q = np.array([[0.0, 0.0, -np.pi / 2], [0, 0, np.pi / 2]])
    c = np.zeros((1, 6, 3))
    c[0, 0] = q[0]
    c[0, 1] = q[1] - q[0]
    assert s.query(q, 1)[:, 0].min() > 0.09 and s.check(c, np.ones(1))[0] == 0
    g = Grid([[1]], 2.0).setup()
    s = Solid(b, g)
    assert s.query([1, 1, 0.7], 3)[0, 0] < 0
    a = np.zeros((50, 50))
    a[25, 25] = 1
    assert Solid(b, Grid(a, 0.05)).query([1.25, 1.25, 0])[0, 0] < 0
    # Orthogonal long thin edges crossing without contained vertices.
    thin = np.array([[-1, -0.01], [1, -0.01], [1, 0.01], [-1, 0.01]])
    mask = np.zeros((7, 7))
    mask[3, 3] = 1
    assert Solid(thin, Grid(mask, 0.3)).query([1.05, 1.05, 0.4])[0, 0] < 0
    s = Solid(b, dots=[[0.1, 0.7]])
    t = np.array([1.3, 0.9, 1.2, 1.4])
    q = np.c_[
        np.linspace(-1, 1, len(t) + 1),
        rng.normal(0, 0.1, len(t) + 1),
        np.linspace(2.75, 3.75, len(t) + 1),
    ]
    c = coeff(q, t)
    J = control(t)
    h = s.query(basis(np.array([0.6])) @ c[1], 4)
    h[0, TIME] = 0.6
    h[0, SEG] = 1
    G = adjoint(h, J, s.radius)
    x = rng.normal(size=(len(t) - 1, 3))
    u = x / [1.0, 1.0, s.radius]
    dp = J @ u
    assert (
        abs(joints(dp, t)[0, -1]).max() < 1e-8 and abs(joints(dp, t)[1, 0]).max() < 1e-8
    )

    def value(e):
        return s.query(basis(np.array([0.6])) @ (c + e * dp)[1], 4)[0, 0]

    jerr = abs((value(1e-6) - value(-1e-6)) / 2e-6 - (G @ x.ravel())[0])
    assert jerr < 1e-6
    # Reject ambiguity at depth limit and test random certificate equivalence.
    mask = rng.random((26, 27)) < 0.035
    mask[7:19, 7:19] = 0
    g = Grid(mask, 0.28).setup()
    s = Solid(b, g)
    checks = 0
    positive = 0
    for j in range(100):
        qs = rng.normal([3.5, 3.5, 0], [0.6, 0.6, 0.5], size=(5, 3))
        if j % 2:
            qs = qs * 0.22 + [3.0, 3.0, 0]
        c = coeff(qs, t)
        status = s.check(c, t)[0]
        other = certify(g, b, c, t)[0]
        assert (status == 1) == (other == "ok")
        checks += 1
        positive += int(status == 1)
    a = Solid(b, dots=[[0, 0.5]])
    c = np.zeros((1, 6, 3))
    c[0, 1, 0] = 2
    c[0, 0, 0] = -1
    assert a.check(c, np.ones(1), 0)[0] == -1 and a.check(c, np.ones(1))[0] == 1
    write(OUT / "solid_checks.csv", results)
    print(
        "checks",
        sum(r["tested"] for r in results),
        "max gap",
        max(r["error"] for r in results),
        "max grad",
        max(r["grad"] for r in results),
        "J",
        jerr,
        "certificates",
        checks,
        positive,
    )


if __name__ == "__main__":
    run()
