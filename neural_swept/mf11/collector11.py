"""Single traversal jointly obtains a proof or a working set of true rows."""

from repair11 import *

collect = define("collect11", I, P, P, P, I, I, I, P, I, P)


def rows(s, c, t, level=2, mode=1):
    a = bern(c, t)
    t = arr(t)
    n = len(t)
    assert 1 <= level <= 8 and 0 <= mode <= 2 and a.shape == (n, 6, 3) and (t > 0).all()
    out = np.empty((max(24, 9 * n), 13))
    m = np.empty(5)
    count = collect(
        s.handle, ptr(a), ptr(t), n, level, mode, ptr(out), len(out), ptr(m)
    )
    return int(m[3]), out[:count], m


def exchange(g, sc, method, steps=8, cap=35, quota=np.inf, trace=None):
    start = now()
    n, q, t, o = sc
    s = Solid(partition(n)[0], g, o if g is None else None, gate=1)
    c = coeff(q, t)
    J = None
    conf = cfg("fast_base")
    v = collections.Counter()
    level, mode = {
        "leaf_min": (2, 0),
        "leaf_near": (2, 1),
        "leaf_multi": (2, 2),
        "leaf_guard": (2, 2),
        "leaf_precise": (3, 2),
    }[method]
    why = "endpoint" if s.query(q[[0, -1]], 0.1)[:, 0].min() < SAFE else "init"
    if why == "init":
        for j in range(steps + 1):
            if ms(start) > cap:
                why = "timeout"
                break
            tic = now()
            code, h, data = rows(s, c, t, level, mode)
            v["area_checks"] += 1
            v["area_ms"] += ms(tic)
            v["offers"] += int(data[4])
            if trace is not None:
                trace.append(dict(c=c.copy(), h=h.copy(), bounds=data[:2]))
            if code == 1:
                why = "ok" if valid_dynamics(c, t) else "dynamics"
                if g is None:
                    point, queries = points(sc, c)
                    v["point_calls"] += queries
                    if not point:
                        why = "point_unresolved"
                break
            why = "unresolved" if code == -1 else "witness"
            if code == -2:
                why = "invalid"
                break
            if j >= steps or not len(h):
                break
            if s.counts()["pairs"] > quota:
                why = "query"
                break
            if method == "leaf_guard" and j >= 3:
                tic = now()
                h = contacts(
                    s,
                    c,
                    t,
                    conf.band,
                    conf.bins,
                    conf.neighbors,
                    conf.refine,
                    conf.merge,
                )
                if not len(h) or h[0, 0] >= SAFE:
                    status, w, *_ = s.check(c, t)
                    if status != 1:
                        h = np.vstack((h, w))
                v["events_ms"] += ms(tic)
            tic = now()
            if J is None:
                J = control(t)
            c, a = step(c, t, J, s, h, conf, j=j)
            v["constraints"] += len(h)
            v["active"] += a["active"]
            v["steps"] += 1
            v["qp_ms"] += ms(tic)
            if a["step_norm"] < 1e-9:
                why = "stalled"
                break
    counts = s.counts()
    queries = counts["pairs"] + int(v["point_calls"])
    elapsed = ms(start)
    if queries > quota:
        why = "query"
    if elapsed > cap:
        why = "timeout"
    r = dict(
        ms=elapsed,
        success=int(why == "ok"),
        reason=why,
        queries=queries,
        wrong=0,
        audit_ms=0.0,
        **counts,
        **{
            k: v[k]
            for k in [
                "steps",
                "area_ms",
                "area_checks",
                "events_ms",
                "qp_ms",
                "active",
                "constraints",
                "offers",
                "point_calls",
            ]
        }
    )
    if why == "ok":
        tic = now()
        w, d = audit(g, sc, c)
        r.update(d, audit_ms=ms(tic))
        if w != "ok":
            r.update(
                success=0,
                wrong=int(w in ["witness", "independent", "below90", "collision"]),
                reason="audit_" + w,
            )
    return r, c if r["success"] else None


def test():
    from solid_data11 import samples

    a = []
    for g, m, sc in samples("pilot", 300):
        name, q, t, o = sc
        s = Solid(partition(name)[0], g, gate=1)
        c = coeff(q, t)
        # Compare successful and rejected trajectories including partial clips.
        for w in [1.0, 0.12, 0.004]:
            z = t * w
            for mode in range(3):
                code, h, info = rows(s, c, z, 2, mode)
                ref = s.check(c, z)[0]
                assert (ref == 1) == (code == 1)
                if code == 1:
                    assert info[0] >= SAFE
                    assert certify(g, s.body, c, z)[0] == "ok"
                if len(h):
                    pts = (basis(h[:, TIME])[:, None, :] @ c[h[:, SEG].astype(int)])[
                        :, 0
                    ]
                    for p, x in zip(pts, h):
                        chk = s.query(p, 0.15, only=int(x[ENTITY]))[0, 0]
                        assert abs(chk - x[0]) < 1e-7
                a.append((code, mode))
    print(len(a), collections.Counter(a))


if __name__ == "__main__":
    test()
