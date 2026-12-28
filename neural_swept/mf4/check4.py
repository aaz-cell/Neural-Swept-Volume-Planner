from block import *


def audit(job):
    id, (name, q, t, o) = job
    c, J, _ = spline(t, bc0(q), q[1:-1])
    rows, logs = events(name, c, t, o, 10, log=True)
    # Every local minimum from all-cell 192-grid reference must be covered at its time.
    v = evaluate(name, q, t, o, "all", "hard_min", "audit", steps=192, sub=2)
    from engine import F

    ref = v.r[:, :, :8]
    ii, jj, kk = np.where(ref[:, :, :, F.d] <= 0.09)
    lost = 0
    for i, j, k in zip(ii, jj, kk):
        u = ref[i, j, k, F.t]
        mask = (
            (logs[:, 7] == i // 2)
            & (logs[:, 0] == j)
            & (logs[:, 1] == k)
            & (logs[:, 2] <= u + 1e-9)
            & (logs[:, 3] >= u - 1e-9)
        )
        lost += int(not mask.any())
    base = gate(name, c, t, o)
    assert np.allclose(
        base[:, 0].min(), verify((name, q, t, o), q, CONFIG)[1]["clearance"], atol=1e-5
    )
    return id, dict(
        id=id,
        n=len(ii),
        miss=lost,
        leaves=len(logs),
        active=len(rows),
        danger=sum(base[:, 0] <= 0.09),
        unseen=name in NAMES[6:],
    )


def tests():
    rng = np.random.default_rng(54)
    q = np.c_[
        np.linspace(0, 6, 11),
        rng.normal(0, 0.02, 11),
        np.unwrap(np.angle(np.exp(1j * np.linspace(3.0, 3.32, 11)))),
    ]
    t = rng.uniform(1.25, 1.6, 10)
    c, J, g = spline(t, bc0(q), q[1:-1])
    trial = q.copy()
    trial[4, 1] += 0.05
    freeze = spline(t, bc0(q), trial[1:-1])[0]
    b = Block("L", c[3:6], t[3:6], np.array([[2.54, 0.21]]), q[4:6], 3, Counter())
    local = c.copy()
    local[3:6] = b.evaluate(trial[4:6])[2]
    outside = np.r_[0:3, 6:10]

    def deviation(u):
        return float(np.max(abs(u[outside] - c[outside])))

    assert deviation(freeze) > 1e-6 and deviation(local) == 0
    j = joints(local, t)
    gap = abs(j[0, :-1] - j[1, 1:]).max()
    assert gap < 1e-9
    # Redistribute time only inside one block with fixed total time.
    delta = np.array([1.0, 0.0, -1.0])
    epsilon = 1e-6
    sub = t[3:6]

    def fn(dt):
        return spline(dt, b.bc, trial[4:6])

    fd = (fn(sub + epsilon * delta)[2][0] - fn(sub - epsilon * delta)[2][0]) / (
        2 * epsilon
    )
    time_err = abs(fd - fn(sub)[2][-3:] @ delta)
    assert time_err < 1e-4
    moved = local.copy()
    moved[3:6] = fn(sub + 0.05 * delta)[0]
    t2 = t.copy()
    t2[3:6] += 0.05 * delta
    h = joints(moved, t2)
    assert abs(h[0, :-1] - h[1, 1:]).max() < 1e-9
    # Unique, exterior, non-vertex closest edge with yaw, translation and support differences.
    name = "rect"
    o = np.array([[2.81, 0.349]])

    def distance(c, o):
        return events(name, c, sub, o, 3)

    w = Block(name, c[3:6], sub, o, q[4:6], 3, Counter())
    a = distance(w.c, o)
    r = a[a[:, 8].argmin()]
    assert r[8] > 0

    def f(z):
        p = w.c + w.J @ z[5:].reshape(-1, 3)
        p[:, 0] += z[2:5]
        return distance(p, o + z[:2])[:, 8].min()

    grad = np.r_[r[11:16], jacobian(r[None], w.J)[0]]
    numerical = np.array([(f(x) - f(-x)) / (2 * epsilon) for x in epsilon * np.eye(11)])
    diff = abs(grad - numerical)
    assert diff.max() < 2e-4, diff
    for ts in [1e-5, 1.0, 10.0]:
        cf = np.zeros((1, 6, 3))
        cf[0, 1, 0] = 2 / ts
        cf[0, 0, 0] = -1
        for method in [3, 8, 10]:
            a = events("rect", cf, np.array([ts]), np.array([[0.0, 0.02]]), method)
            assert a[:, 8].min() < 0
    z = dict(
        join=gap,
        time_fd=time_err,
        freeze_outside=deviation(freeze),
        local_outside=deviation(local),
        duration_outside=deviation(moved),
        gradient=diff.tolist(),
    )
    print(z, flush=True)
    dump(R4 / "checks.json", z)


if __name__ == "__main__":
    tests()
    for n in NAMES:
        world(n)
    rows = repeat("recall", list(scenes()), audit)
    save("recall", rows)
    print(len(rows), sum(r["n"] for r in rows), sum(r["miss"] for r in rows))
    assert not any(r["miss"] for r in rows)
