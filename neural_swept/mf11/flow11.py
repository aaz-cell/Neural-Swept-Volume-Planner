"""Monotone jerk reduction with verified, locally shared knot velocities."""

from solid11 import *

native_limits = define("limits11", I, P, P, I, P, P)


def limits(c, t):
    c = arr(c)
    t = arr(t)
    if (
        t.ndim != 1
        or c.shape != (len(t), 6, 3)
        or len(t) == 0
        or not np.isfinite(c).all()
        or not (np.isfinite(t) & (t > 0)).all()
    ):
        raise ValueError("invalid limits data")
    ctrl = bern(c, t)
    codes = np.empty(len(t), np.int32)
    info = np.empty((len(t), 4))
    native_limits(ptr(ctrl), ptr(t), len(t), ptr(codes), ptr(info))
    return codes, info


def proposal(p, t):
    # Minimize the separable quadratic majorant of the jerk energy.
    v = np.zeros_like(p)
    d = np.diff(p, axis=0)
    w = d / t[:, None] ** 4
    r = 1.0 / t**3
    v[1:-1] = (w[:-1] + w[1:]) / (r[:-1] + r[1:])[:, None]
    return v


def terms(c, t, v):
    z = c.copy()
    a = v[:-1]
    b = v[1:]
    z[:, 1] += a
    z[:, 3] -= (6 * a + 4 * b) / t[:, None] ** 2
    z[:, 4] += (8 * a + 7 * b) / t[:, None] ** 3
    z[:, 5] -= (3 * a + 3 * b) / t[:, None] ** 4
    return z


reserve_fn = define("reserve11", I, P, P, I, D, P)


def extended(s, c, t, level=0.094):
    ctrl = bern(c, t)
    info = np.empty(len(t), np.int32)
    if reserve_fn(s.handle, ptr(ctrl), len(t), level, ptr(info)) != len(t):
        raise ValueError("bad margin")
    return info


def connect(s, p, c, t, cap=300.0, rounds=5, reserve=False):
    start = time.perf_counter()
    v = proposal(p, t)
    w = np.ones(len(p))
    dirty = np.arange(len(t))
    a = c.copy()
    stats = collections.Counter()
    for j in range(rounds + 1):
        if (time.perf_counter() - start) * 1000 > cap:
            break
        z = terms(c, t, v * w[:, None])
        affected = t[dirty]
        updated = z[dirty]
        ok = limits(updated, affected)[0] == 1
        stats["speed_fails"] += int((~ok).sum())
        if ok.any():
            if reserve:
                # Preserve strictly feasible primitive joins if a knot cannot be relaxed.
                changed = np.any(updated[ok] != c[dirty[ok]], axis=(1, 2))
                good = np.ones(len(changed), bool)
                if changed.any():
                    good[changed] = (
                        extended(s, updated[ok][changed], affected[ok][changed]) == 1
                    )
            else:
                good = s.check(updated[ok], affected[ok], all_segments=True)[3] == 1
            ok[ok] = good
            stats["tried_intervals"] += len(good)
            stats["collision_fails"] += int((~good).sum())
        stats["rounds"] += 1
        a[dirty[ok]] = updated[ok]
        if ok.all():
            stats["flow_knots"] = int(
                (np.linalg.norm(v * w[:, None], axis=1) > 1e-8).sum()
            )
            stats["stops"] = len(t) - 1 - stats["flow_knots"]
            return a, dict(stats)
        bad = dirty[~ok]
        old = w.copy()
        # Damping is shared by both adjacent segments at the knot.
        change = np.unique(np.r_[bad, bad + 1])
        w[change] *= 0.5 if j + 2 < rounds else 0.0
        changed = np.flatnonzero(old != w)
        if not len(changed):
            break
        dirty = np.union1d(bad, np.r_[changed - 1, changed])
        dirty = dirty[(dirty >= 0) & (dirty < len(t))]
    stats.update(rollback=1)
    return c, dict(stats, flow_knots=0, stops=len(t) - 1)


def test():
    from front11 import profile
    from repair11 import metrics, joints

    rng = np.random.default_rng(116111)
    worst = 0
    results = []
    for _ in range(240):
        n = int(rng.integers(2, 32))
        q = rng.uniform(-2.0, 2.0, (n + 1, 3)).cumsum(0)
        c, t = profile(q)
        d = np.diff(q, axis=0)
        v = proposal(q, t) * rng.uniform(size=(n + 1, 1))
        a = terms(c, t, v)
        assert metrics(a, t)["join"] < 1e-8
        assert np.max(abs(a[:, 0] - q[:-1])) < 1e-8
        r = metrics(a, t)["jerk"]
        initial = metrics(c, t)["jerk"]
        assert r <= initial + 1e-7
        u = v[:-1] * t[:, None]
        z = v[1:] * t[:, None]
        err = np.sum(
            (-720 * d * (u + z) + 192 * (u * u + z * z) + 336 * u * z) / t[:, None] ** 5
        )
        worst = max(worst, abs(err - (r - initial)))
        status, cert = limits(a, t)
        probe = basis(t[:, None] * np.linspace(0, 1, 501), 1) @ a
        acc = basis(t[:, None] * np.linspace(0, 1, 501), 2) @ a
        raw = np.maximum.reduce(
            [
                np.linalg.norm(probe[:, :, :2], axis=2) / 1.25,
                abs(probe[:, :, 2]) / 2.1,
                np.linalg.norm(acc[:, :, :2], axis=2) / 1.55,
                abs(acc[:, :, 2]) / 4.5,
            ]
        ).max(1)
        assert (raw <= cert[:, 1] + 1e-10).all()
        assert (limits(c, t)[0] == 1).all()
        results.append([n, (status == 1).sum(), r / initial])
    assert worst < 1e-6
    # Velocity extremum between two MF10 mid-calculation samples.
    x = 21.5 / 64
    c = np.zeros((1, 6, 3))
    c[0, 1, 0] = 1.25002 - x * x
    c[0, 2, 0] = x
    c[0, 3, 0] = -1.0 / 3
    assert valid_dynamics(c, np.ones(1))
    assert limits(c, np.ones(1))[0][0] == 0
    print(
        "jerk bound, derivative intervals",
        len(results),
        np.sum(results, 0)[:2],
        np.mean(results, 0)[2],
        worst,
    )


def archive(tag):
    rows = read(OUT / (tag + ".csv"))
    out = []
    for (k,), batch in group(
        [r for r in rows if r["success"] == "1"], "archive"
    ).items():
        with np.load(OUT / tag / k, allow_pickle=False) as f:
            for r in batch:
                prefix = r["record"]
                c, t = f[prefix + "_c"], f[prefix + "_t"]
                start = time.perf_counter()
                x, info = limits(c, t)
                elapsed = (time.perf_counter() - start) * 1000
                out.append(
                    dict(
                        uid=r["uid"],
                        method=r["method"],
                        dataset=r["dataset"],
                        ms=elapsed,
                        status=(
                            "violation"
                            if 0 in x
                            else ("unresolved" if -1 in x else "ok")
                        ),
                        n=len(t),
                        sampled=r["dynamic"],
                        lower=info[:, 0].max(),
                        upper=info[:, 1].max(),
                        max_depth=info[:, 3].max(),
                    )
                )
    write(OUT / (tag + "_dynamics.csv"), out)
    print(
        tag,
        "continuous dynamics",
        len(out),
        collections.Counter(v["status"] for v in out),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        archive(sys.argv[1])
