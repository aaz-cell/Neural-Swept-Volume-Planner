"""One condensed subproblem across disjoint clamped blocks. Independent acceptance, then repair."""

from study4 import *


@lru_cache(128)
def response(times):
    t = np.array(times)
    n = len(t)
    return spline(t, np.zeros((6, 3)), np.zeros((n - 1, 3)))[1]


def step(c, t, a, ranges, s):
    # Lift separately clamped support perturbations. Columns outside all blocks vanish exactly.
    tic = perf_counter()
    ids = [j for l, h in ranges for j in range(l + 1, h)]
    J = np.zeros((len(t), 6, len(ids)))
    j = 0
    for l, h in ranges:
        J[l:h, :, j : j + h - l - 1] = response(tuple(t[l:h]))
        j += h - l - 1
    s["setup_ms"] += (perf_counter() - tic) * 1e3
    tic = perf_counter()
    G = jacobian(a, J)
    ix = merge(a, G, t)
    G = G[ix]
    b = 0.09 - a[ix, 8]
    s["constraints"] += len(b)
    K = jerk_matrix(t)
    U = J.reshape(-1, len(ids))
    g = 0.0003 * U.T @ (K @ c).reshape(-1, 3)
    H = 1.1 * np.eye(len(ids)) + 0.0003 * U.T @ (K @ J).reshape(-1, len(ids))
    s["chain_ms"] += (perf_counter() - tic) * 1e3
    tic = perf_counter()

    def loss(z):
        x = z.reshape(-1, 3)
        r = (b - G @ z).clip(0)
        return (0.5 * (H @ x) + g).ravel() @ z + 10 * r @ r, (
            H @ x + g
        ).ravel() - 20 * r @ G

    result = minimize(
        loss,
        np.zeros(3 * len(ids)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.14, 0.14)] * (3 * len(ids)),
        options=dict(maxiter=12, gtol=1e-6),
    )
    s["qp_ms"] += 1e3 * (perf_counter() - tic)
    s["iters"] += result.nit
    tic = perf_counter()
    z = c + J @ result.x.reshape(-1, 3)
    s["minco_ms"] += (perf_counter() - tic) * 1e3
    return z, ids, result.fun


def compact(scene, key):
    name, q, t, o = scene
    n = len(t)
    s = Counter()
    tic = perf_counter()
    c = spline(t, bc0(q), q[1:-1], False)[0]
    c0 = c.copy()
    s["minco_ms"] = (perf_counter() - tic) * 1e3
    method = 8 if key.endswith("N") else 10
    local = key.startswith("Patch")
    a = events(name, c, t, o, method, s)
    init = len(a)
    attempts = []
    used = set()
    touched = set()
    v = None
    for attempt in range(2):
        tick = perf_counter()
        if len(a) and (a[:, 8] < 0.09).any():
            ranges = (
                spans(
                    [
                        (max(0, l - 1 - attempt), min(n, h + 1 + attempt))
                        for l, h in map(lambda r: around(r, t), a)
                    ]
                )
                if local
                else [[0, n]]
            )
            s["select_ms"] += (perf_counter() - tick) * 1e3
            z, ids, pred = step(c, t, a, ranges, s)
            used.update(ids)
            for l, h in ranges:
                touched.update(range(l, h))
            attempts.append(dict(ranges=ranges, pred=pred))
        else:
            z = c
        tick = perf_counter()
        v = gate(name, z, t, o)
        m = stats4(z, t, v)
        s["verify_ms"] += 1e3 * (perf_counter() - tick)
        s["verify_calls"] += v[:, 4].sum()
        if valid(m) or not len(a):
            break
        if attempt == 0:
            # Keep the original reference until the first verified solution.
            # Expand around both previous events and newly discovered conflicts.
            extra = events(name, z, t, o, method, s)
            # Re-evaluate at the additional times on the original trajectory.
            if len(extra):
                x = extra[:, 22].astype(int)
                times = extra[:, 7]
                p = (basis(times)[:, None] @ c[x])[:, 0]
                vec = o[extra[:, 0].astype(int)] - p[:, :2]
                co = np.cos(p[:, 2])
                sn = np.sin(p[:, 2])
                coords = np.c_[
                    vec[:, 0] * co + vec[:, 1] * sn, vec[:, 1] * co - vec[:, 0] * sn
                ]
                hit = np.empty((len(extra), 17))
                core.geom4(world(name), len(extra), coords, hit)
                s["sdf"] += len(extra)
                gx = co * hit[:, 13] - sn * hit[:, 14]
                gy = sn * hit[:, 13] + co * hit[:, 14]
                extra[:, 8] = hit[:, 12]
                extra[:, 11:13] = np.c_[gx, gy]
                extra[:, 9:11] = (
                    o[extra[:, 0].astype(int)] - extra[:, 8, None] * extra[:, 11:13]
                )
                extra[:, 13:16] = np.c_[-gx, -gy, vec[:, 1] * gx - vec[:, 0] * gy]
                a = np.vstack([a, extra])
    direct = valid(m)
    if not direct:
        tick = perf_counter()
        b = Block(name, c, t, o, q[1:-1], -2, s)
        hist = {}
        z, _ = optimize(b, policy["Screen"], s, hist, float("inf"))
        used.update(range(1, n))
        touched.update(range(n))
        s["repair_ms"] += 1e3 * (perf_counter() - tick)
        tick = perf_counter()
        v = gate(name, z, t, o)
        m = stats4(z, t, v)
        s["verify_ms"] += 1e3 * (perf_counter() - tick)
        s["verify_calls"] += v[:, 4].sum()
    outside = sorted(set(range(n)) - touched)
    assert np.max(abs(z[outside] - c0[outside]), initial=0) == 0
    elapsed = (perf_counter() - tic) * 1e3
    ok = valid(m)
    r = dict(
        key=key,
        ms=elapsed,
        success=int(ok and elapsed <= 3000),
        valid=int(ok),
        segments=n,
        variables=3 * (n - 1),
        active=len(used) * 3,
        optimized=len(touched),
        initial_active=init,
        untouched=1 - len(touched) / n,
        reduction=1 - len(used) / (n - 1),
        repair=int(not direct),
        local_direct=int(direct and local and len(touched) < n and attempt == 0),
        global_used=int(len(touched) == n),
        expansions=attempt,
        queries=s["verify_calls"] + s["sdf"],
        reason=(
            "timeout"
            if elapsed > 3000
            else (
                "ok"
                if ok
                else (
                    "dynamics"
                    if m["dynamic"] > 1.000001
                    else "collision" if m["clearance"] <= 0 else "uncertified"
                )
            )
        ),
        **m,
    )
    for k in (
        meters4
        + "verify_ms verify_calls minco_ms setup_ms chain_ms qp_ms select_ms constraints repair_ms iters".split()
    ):
        r[k] = s[k]
    return r, dict(coeff=z, trace=attempts)


def trial(job):
    id, scene = job
    keys = ["Screen", "E2", "Joint", "Patch", "PatchN"]
    rec = []
    tr = {}
    for k in np.random.default_rng(
        int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    ).permutation(keys):
        r, z = plan4(scene, k) if k in policy else compact(scene, k)
        rec.append(dict(id=id, **r))
        tr[k] = z
    name, q, t, o = scene
    return id, dict(rows=rec, tr=tr, q=q, t=t, o=o, name=name)


def cases():
    for n in [20, 50, 100]:
        for d in [1, 5, 20, 60]:
            for i in range(30, 60):
                yield f"fresh_{n}_{d}_{i}", long_scene(n, d, i)


if __name__ == "__main__":
    for name in NAMES:
        world(name)
    jobs = list(cases())
    np.random.default_rng(518).shuffle(jobs)
    rows = repeat("fresh", jobs, trial, 16)
    save("fresh", [r for a in rows for r in a["rows"]])
