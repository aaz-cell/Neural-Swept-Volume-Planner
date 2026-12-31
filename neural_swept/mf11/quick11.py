"""Higher-resolution pose escape after coarse local graph exhaustion.
The base solve and both local searches draw on one nonrenewable clock.
"""

from local11 import *
from turn_trial11 import tilecase

quick = ct.CDLL(str(OUT / "quick11.so")).sparse_lift11
quick.argtypes = [P, P, I, I, I, D, I, D, I, I, P, I, P]
quick.restype = I


def lookup(s, q, f, k, joint, cache, cap, limit=20000):
    p = np.empty((512, 3))
    info = np.zeros(5)
    q = arr(q)
    assert q.ndim == 2 and q.shape[1] == 3
    z = quick(
        s.handle,
        ptr(q),
        len(q),
        f,
        k,
        1.35,
        limit,
        0.001 * cap,
        int(joint),
        cache,
        ptr(p),
        len(p),
        ptr(info),
    )
    extra = dict(
        zip(
            ["extra_nodes", "extra_edges", "dst_queries", "dst_fails", "dst_hits"],
            map(int, info),
        )
    )
    if z > 1:
        assert np.max(abs(q[[0, -1]] - p[[0, z - 1]])) < 1e-10
    return z, p[:z].copy() if z > 1 else None, extra


def experiment():
    rng = np.random.default_rng(114000)
    pin()
    rows = []
    for i in range(84):
        occ = rng.uniform(size=(10, 14)) < rng.uniform(0.1, 0.4)
        corners = np.array([[1, 1], [8, 12]])
        occ[:3, :3] = False
        occ[-3:, -3:] = False
        g = Grid(occ, 1.0, [-1.3, 0.7, i * 0.549]).setup()
        b = partition(["rect", "long", "L", "U"][i % 4])[0]
        s = Solid(b, g, gate=1)
        q = np.c_[g.world(corners), rng.normal(size=2)]
        f, k, joint = 2, 8, i // 4 % 2
        prev, path = attempt(s, q, f, k, joint, 5000.0, maxloops=20000)
        for memo in (0, 1):
            s.clear()
            tic = now()
            code, p, extra = lookup(s, q, f, k, joint, memo, 5000.0)
            dt = ms(tic)
            assert code == prev["found"] and (
                path is None or np.array_equal(path, p)
            ), (i, prev, code)
            if p is not None:
                c, t = profile(p)
                from hull11 import audit_hulls

                result = audit_hulls(g, b, c, t)
                assert result[0] in ("ok", "unresolved"), result
            rows.append(
                dict(trial=i, memo=memo, code=code, ms=dt, **extra, **s.counts())
            )
    write(OUT / "memo_tests.csv", rows)
    for flag in (0, 1):
        r = [x for x in rows if x["memo"] == flag]
        print(
            flag,
            len(r),
            sum(x["code"] > 0 for x in r),
            np.mean([x["ms"] for x in r]),
            np.mean([x["pairs"] for x in r]),
        )
    g, m, sc = tilecase()
    n, q, t, o = sc
    s = Solid(partition(n)[0], g, gate=1)
    rows = []
    for i in range(10):
        for memo in rng.permutation([0, 1]):
            s.clear()
            tic = now()
            z, p, a = lookup(s, q, 8, 32, 1, int(memo), 1000.0)
            rows.append(
                dict(trial=i, memo=int(memo), code=z, ms=ms(tic), **a, **s.counts())
            )
            assert z == 14
    write(OUT / "memo_trial.csv", rows)
    print(rows[:2])


def stacked(grid, sc, method, cap=35.0, trace=None, record=None):
    if method == "screen":
        return pipeline(grid, sc, method, cap, trace, record)
    assert method in ("memo", "eager")
    tic = now()
    r, c = pipeline(grid, sc, "screen", cap, trace, record)
    if c is not None or grid.discs or grid.r < 0.5 or r["reason"] != "front":
        return r, c
    name, q, t0, obs = sc
    t1 = now()
    body = partition(name)[0]
    s = Solid(body, grid, gate=1)
    allowance = cap - ms(tic)
    if allowance <= 0:
        r.update(ms=ms(tic), reason="timeout")
        return r, None
    code, p, stats = lookup(s, q, 8, 32, True, int(method == "memo"), allowance)
    r.update(stats, extra_code=code)
    r["front_ms"] += ms(t1)
    r["expanded"] += stats["extra_nodes"]
    r["graph_edges"] += stats["extra_edges"]
    why = {-3: "front_limit", -2: "limit", -1: "timeout", 0: "front"}.get(code, "ok")
    if p is not None:
        ans = lift(p, t0)
        if ans is None:
            why = "duration"
        else:
            c, t = ans
            r.update(stop_count=len(p) - 2, new_knots=len(t) - len(t0))
            state, w, bounds, _ = s.check(c, t)
            r["area_checks"] += 1
            if trace is not None:
                trace.append(dict(c=c, t=t, w=w, code=state))
            if state != 1:
                why = "witness" if state == 0 else "unresolved"
            elif not valid_dynamics(c, t) or not (limits(c, t)[0] == 1).all():
                why = "bounds"
            else:
                r.update(area_lower=bounds[0], area_upper=bounds[1])
    for key, v in s.counts().items():
        r[key] = r[key] + v if key != "depth" else max(v, r[key])
    r["queries"] += s.counts()["pairs"]
    dt = ms(tic)
    if dt > cap:
        why = "timeout"
    if why == "ok":
        begin = now()
        res, ext = audit(grid, (name, q, t, obs), c)
        r.update(ext, audit_ms=ms(begin))
        if res != "ok":
            why = "audit_" + res
            r["wrong"] = int(res in ("witness", "independent"))
    r.update(reason=why, success=int(why == "ok"), ms=dt, over=max(0.0, dt - cap))
    if why == "ok" and record is not None:
        record.update(coefficients=c, durations=t)
    return r, c if why == "ok" else None


if __name__ == "__main__":
    if len(sys.argv) == 1:
        experiment()
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3:], engine=stacked)
