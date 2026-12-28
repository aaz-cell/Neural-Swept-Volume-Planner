"""Paired local optimization with independent full-trajectory acceptance."""

from block import *
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Policy:
    method: int = 10
    local: bool = False
    variables: int = 0
    expand: int = 0
    solver: int = 1
    cache: bool = False


policy = {
    "E0": Policy(-1),
    "E1": Policy(0),
    "E2": Policy(),
    "E3": Policy(8),
    "E4": Policy(10, False, 4),
    "E5": Policy(8, False, 4),
    "E6": Policy(10, True),
    "E7": Policy(8, True),
    "E8": Policy(10, True, 0, 1),
    "E9": Policy(8, True, 0, 1),
    "E10": Policy(8, True, 6, 1, 5),
    "E11": Policy(8, True, 6, 1, 5, True),
    "Geo10": Policy(10, True, 6, 1, 5),
    "Geo11": Policy(10, True, 6, 1, 5, True),
    "Screen": Policy(-2),
    "Brent": Policy(3),
}
policy.update({"V" + str(k): Policy(10, False, k) for k in range(7)})
policy.update({"W" + str(k): Policy(10, True, 0, k, 4) for k in range(6)})
policy.update(
    {"S" + str(k): Policy(10, True, 6 if k == 5 else 0, 1, k) for k in range(6)}
)


def spans(ranges):
    out = []
    for l, h in sorted(map(tuple, ranges)):
        if out and l < out[-1][1]:
            out[-1][1] = max(out[-1][1], h)
        else:
            out.append([l, h])
    return out


def around(k, t):
    i = int(k[22])
    mid = i + int(k[7] >= t[i] / 2)
    mid = min(max(mid, 1), len(t) - 1)
    return mid - 1, mid + 1


def grow(ranges, n, k, pressure, t):
    out = []
    for l, h in ranges:
        left = right = 1
        if k == 2:
            left = right = max(1, (h - l) // 2)
        if k == 3:
            if (
                pressure.get((l, h), (0, 0, 0))[0] > pressure.get((l, h), (0, 0, 0))[1]
                and l
            ):
                left, right = 1, 0
            elif h < n:
                left, right = 0, 1
        if k == 4 and pressure.get((l, h), (0, 0, 0))[2] > 0.03:
            left = right = 2
        if k == 5:
            # Minimum preparation horizon for a nominal 0.35 rad rotation from rest.
            left = 1
            while left < l and sum(t[l - left : l]) < 2 * np.sqrt(0.35 / 4.5):
                left += 1
            left += 1
        out.append((max(0, l - left), min(n, h + right)))
    return spans(out)


def qp(b, x, state, ids, radius, stat):
    tick = perf_counter()
    val, _, c, a, G, g, extra, rhs = state
    cols = (ids[:, None] * 3 + np.arange(3)).ravel()
    H = np.kron(b.H[np.ix_(ids, ids)], np.eye(3))
    A = np.vstack([G, *extra])[:, cols]
    low = np.r_[0.09 - a[:, 8], rhs]
    n, m = A.shape
    S = osqp.OSQP()
    limit = np.tile([radius, radius, min(0.16, radius / 0.5)], len(ids))
    mat = sparse.vstack(
        [sparse.hstack([A, sparse.eye(n)]), sparse.eye(n + m)], format="csc"
    )
    P = sparse.block_diag([H, 1.0e-6 * sparse.eye(n)], format="csc")
    S.setup(
        P=sparse.triu(P, format="csc"),
        q=np.r_[g[cols], np.full(n, 2.0)],
        A=mat,
        l=np.r_[low, -limit, np.zeros(n)],
        u=np.r_[np.full(n, np.inf), limit, np.full(n, np.inf)],
        verbose=False,
        eps_abs=1e-5,
        eps_rel=1e-5,
        max_iter=1600,
    )
    r = S.solve(raise_error=False)
    stat["qp_ms"] += 1000 * (perf_counter() - tick)
    stat["qp_calls"] += 1
    if (
        r.info.status_val not in (1, 2)
        or not np.isfinite(r.x).all()
        or np.any(abs(r.x[:m]) > limit + 0.0005)
    ):
        stat["qp_failed"] += 1
        return None, 1.0, 0
    z = x.copy()
    z[ids] += r.x[:m].reshape(-1, 3)
    delta = r.x[:m]
    slack = r.x[m:].max(initial=0)
    predicted = (
        2 * (low.clip(0).sum() - (low - A @ delta).clip(0).sum())
        - g[cols] @ delta
        - 0.5 * delta @ H @ delta
    )
    return z, slack, predicted


def merit(state):
    val, _, _, a, _, _, _, rhs = state
    h = (0.09 - a[:, 8]).clip(0)
    return val - 10 * (h @ h) + 2 * (h.sum() + np.sum(np.maximum(0, rhs)))


def optimize(b, cfg, stat, hist, deadline):
    q = b.q.copy()
    p = {0: 1, 1: 2, 2: 4}.get(cfg.solver, 2)
    lin = cfg.solver >= 3
    st = b.evaluate(q, p, lin)

    def choose(st):
        tick = perf_counter()
        a = st[3]
        G = st[4]
        use = a[:, 8] < 0.09
        ids, coverage, score = select(
            a[use],
            G[use],
            b.t,
            cfg.variables,
            np.linalg.norm(partition(b.name)[0], axis=1).max(),
        )
        stat["select_ms"] += (perf_counter() - tick) * 1000
        stat["cover"] += coverage
        stat["selections"] += 1
        return ids, score

    ids, score = choose(st)
    hist.update(
        selected=ids.tolist(), score=score.tolist(), steps=[], initial=float(st[0])
    )
    active = set(ids)
    if not lin:
        accepted = q.copy()

        def fn(z):
            if perf_counter() >= deadline:
                raise Timeout()
            y = q.copy()
            y[ids] = z.reshape(-1, 3)
            f = st if np.array_equal(y, q) else b.evaluate(y, p)
            return f[0], f[1].reshape(-1, 3)[ids].ravel()

        def cb(z):
            accepted[ids] = z.reshape(-1, 3)
            stat["iters"] += 1

        try:
            r = minimize(
                fn,
                q[ids].ravel(),
                method="L-BFGS-B",
                jac=True,
                callback=cb,
                options=dict(maxiter=8, maxls=15, gtol=1e-5, ftol=1e-10, maxcor=6),
            )
            accepted[ids] = r.x.reshape(-1, 3)
            hist["status"] = str(r.message)
            stat["line_fail"] += int("ABNORMAL" in hist["status"])
        except Timeout:
            hist["status"] = "timeout"
        q = accepted
    else:
        rad = 0.07
        for _ in range(1 if cfg.solver == 3 else 4):
            if perf_counter() >= deadline:
                break
            z, slack, pred = qp(b, q, st, ids, rad, stat)
            new = b.evaluate(z, 2, True) if z is not None else None
            gain = merit(st) - merit(new) if new else 0.0
            ratio = gain / max(pred, 1e-10)
            take = bool(new and pred > 0 and ratio > 0.05)
            hist["steps"].append([pred, gain, rad, slack, take])
            if take:
                q, st = z, new
                stat["accepted"] += 1
            rad = (
                min(0.14, rad * 1.4)
                if take and ratio > 0.75
                else rad * 0.5 if not take or ratio < 0.25 else rad
            )
            if cfg.variables == 6 and (not take or slack > 0.002) and len(ids) < len(q):
                # Retain old rows, add support with strongest remaining independent-row norm.
                accum = np.linalg.norm(
                    st[4].reshape(len(st[3]), len(q), 3), axis=(0, 2)
                )
                accum[ids] = -1
                ids = np.sort(np.r_[ids, accum.argmax()])
                active.update(ids)
                stat["variable_expansions"] += 1
            if take and not len(st[3]):
                break
    slack = max([v[3] for v in hist["steps"]], default=0)
    hist["used"] = sorted(int(i) for i in active)
    return b.c + b.J @ (q - b.q), (score[0], score[-1], slack)


def valid(m):
    return bool(
        m["lower"] > 0
        and m["dynamic"] <= 1.000001
        and m["join"] < 1e-7
        and np.isfinite(list(m.values())).all()
    )


def plan4(scene, key, limit=3000):
    name, q, t, o = scene
    cfg = policy[key]
    t = np.ascontiguousarray(t, float)
    o = np.ascontiguousarray(o, float).reshape(-1, 2)
    n = len(t)
    start = perf_counter()
    deadline = start + limit / 1000
    s = Counter()
    trace = []
    used = set()
    touched = set()
    c0 = spline(t, bc0(q), q[1:-1], False)[0]
    c = c0.copy()
    s["minco_ms"] = (perf_counter() - start) * 1000
    a = events(name, c, t, o, cfg.method, s)
    initial = a[a[:, 8] < 0.09]
    intervals = spans([around(r, t) for r in initial]) if cfg.local else [[0, n]]
    first = intervals.copy()
    total_active = len(initial)
    global_used = False
    cache = None
    # Outside a block coefficients, map, durations and absolute knot times stay fixed.
    for it in range(6):
        if perf_counter() >= deadline:
            break
        if it and not cfg.expand:
            break
        if it == 5:
            intervals = [[0, n]]
        changed = np.zeros(n, bool)
        pressure = {}
        if it:
            s["expansions"] += 1
        if cfg.local and intervals == [[0, n]]:
            global_used = True
        for l, h in intervals:
            if perf_counter() >= deadline:
                break
            block = Block(name, c[l:h], t[l:h], o, q[l + 1 : h], cfg.method, s)
            hist = dict(round=it, l=l, h=h)
            c[l:h], pressure[l, h] = optimize(block, cfg, s, hist, deadline)
            trace.append(hist)
            changed[l:h] = True
            used.update(l + 1 + i for i in hist["used"])
            touched.update(range(l, h))
        if not cfg.expand or global_used or perf_counter() >= deadline:
            break
        tic = perf_counter()
        if cfg.cache and cache is not None:
            for l, h in intervals:
                cache[l:h] = gate(name, c[l:h], t[l:h], o)
            s["incremental_calls"] += cache[changed, 4].sum()
            s["cache_hits"] += int((~changed).sum())
        else:
            cache = gate(name, c, t, o)
            s["incremental_calls"] += cache[:, 4].sum()
        m = stats4(c, t, cache)
        s["incremental_ms"] += (perf_counter() - tic) * 1000
        if valid(m):
            break
        more = []
        for k in np.flatnonzero(cache[:, 1] <= 0):
            if not changed[k]:
                more.append((max(0, k - 1), min(n, k + 2)))
        if not intervals or (m["dynamic"] > 1.000001 and not more):
            intervals = [[0, n]]
        else:
            intervals = spans(grow(intervals, n, cfg.expand, pressure, t) + more)
    tic = perf_counter()
    v = gate(name, c, t, o)
    m = stats4(c, t, v)
    s["verify_ms"] = (perf_counter() - tic) * 1000
    s["verify_calls"] = v[:, 4].sum()
    if cache is not None and np.array_equal(cache[:, :4], v[:, :4]):
        s["matched"] = 1
    ok = valid(m)
    elapsed = 1000 * (perf_counter() - start)
    success = int(ok and elapsed <= limit)
    frozen = sorted(set(range(n)) - touched)
    deviation = abs(c[frozen] - c0[frozen]).max(initial=0)
    assert deviation == 0
    k = int(v[:, 1].argmin())
    fail = (
        "ok"
        if success
        else (
            "timeout"
            if elapsed > limit
            else (
                "dynamics"
                if m["dynamic"] > 1.000001
                else "collision" if m["clearance"] <= 0 else "uncertified"
            )
        )
    )
    rec = dict(
        key=key,
        name=name,
        limit=limit,
        ms=elapsed,
        success=success,
        valid=int(ok),
        reason=fail,
        segments=n,
        optimized=len(touched),
        variables=3 * (n - 1),
        active=3 * len(used),
        reduction=1 - len(used) / (n - 1),
        untouched=len(frozen) / n,
        outside=deviation,
        initial_active=total_active,
        initial_segments=sum(h - l for l, h in first),
        local_duration=sum(t[list(touched)]),
        local_direct=int(
            cfg.local and success and not global_used and not s["expansions"]
        ),
        expanded_success=int(
            cfg.local and success and not global_used and s["expansions"] > 0
        ),
        global_success=int(global_used and success),
        global_used=int(global_used),
        worst=k,
        obstacle=int(v[k, 3]),
        critical=float(sum(t[:k]) + v[k, 2]),
        **m
    )
    for col in (
        meters4
        + "pairs reconstructed setup_ms minco_ms evals chain_ms constraints select_ms cover selections qp_ms qp_calls qp_failed accepted variable_expansions iters line_fail expansions incremental_ms incremental_calls cache_hits verify_ms verify_calls matched".split()
    ):
        rec[col] = s[col]
    rec["queries"] = s["sdf"] + s["incremental_calls"] + s["verify_calls"]
    return rec, dict(trace=trace, coeff=c)
