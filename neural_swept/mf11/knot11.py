"""Insert supports without changing time, geometry or end PVA at insertion."""

from solid11 import *


def insert(q, t, c, ids, fraction=0.5):
    ids = np.unique(np.array(ids, dtype=int))
    assert len(ids) and min(ids) >= 0 and max(ids) < len(t)
    mid = t[ids] * fraction
    assert mid.shape == ids.shape and (mid > 0).all() and (mid < t[ids]).all()
    # The constant term of the shifted right polynomial is the new knot.
    # Recover all support positions from the *current*, updated polynomial.
    knots = np.vstack((c[:, 0], basis(t[-1]) @ c[-1]))
    vals = (basis(mid)[:, None, :] @ c[ids])[:, 0]
    new = np.insert(knots, ids + 1, vals, axis=0)
    new[[0, -1]] = q[[0, -1]]
    dt = t.copy()
    dt[ids] -= mid
    dt = np.insert(dt, ids, mid)
    # Current curve is the clamped minimum-jerk solution on this grid too:
    # it was optimal over the larger set without the new interpolation rows.
    f = coeff(new, dt)
    return new, dt, f


def test():
    rng = np.random.default_rng(12005)
    from repair11 import dynamic_ok, metrics

    worst = np.zeros(4)
    for j in range(80):
        n = int(rng.integers(3, 19))
        t = rng.uniform(1.2, 4.1, size=n)
        q = rng.normal(size=(n + 1, 3)).cumsum(0)
        c = coeff(q, t)
        ids = np.unique(rng.integers(0, n, n))
        p, w, g = insert(
            q, t, c, ids, 0.5 if j % 2 else rng.uniform(0.31, 0.69, len(ids))
        )
        assert abs(t.sum() - w.sum()) < 1e-10
        x = np.linspace(0, t.sum(), 137)

        def at(d, v, k):
            a = np.r_[0, v.cumsum()]
            ix = np.searchsorted(a[1:], x).clip(0, len(v) - 1)
            return (basis(x - a[ix], k)[:, None] @ d[ix])[:, 0]

        worst[:3] = np.maximum(
            worst[:3], [np.max(abs(at(c, t, k) - at(g, w, k))) for k in range(3)]
        )
        worst[3] = max(worst[3], abs(metrics(c, t)["jerk"] - metrics(g, w)["jerk"]))
    assert worst.max() < 1e-6, worst
    print("80 knot insertion identities, maximum PVA and jerk errors", worst)


def support(s, c, t, ids, mode):
    if mode == "fast_adapt":
        return ids, 0.5
    if mode == "fast_bridge":
        ids = np.intersect1d(
            np.unique(np.concatenate((ids, ids + 1, ids - 1))), np.where(t >= 1.8)[0]
        )
        return ids, 0.5
    # Resolve a representative dangerous time only on uncertified intervals.
    u = np.linspace(0.15, 0.85, 9)
    poses = basis(t[ids, None] * u) @ c[ids]
    d = s.query(poses, 0.15)[:, 0].reshape(len(ids), len(u))
    w = np.maximum(0.1 - d, 0) ** 2
    frac = (w @ u + 0.000025) / (w.sum(1) + 0.00005)
    return ids, np.clip(frac, 0.32, 0.68)


if __name__ == "__main__":
    test()
