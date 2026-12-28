"""Separate feasibility study. All profiles must prove a 90 mm lower clearance."""

from refine4 import *


# An additional projection addresses the gap left by the soft objective.
def strict(s, key):
    name, q, t, o = s
    n = len(t)
    stat = Counter()
    tic = perf_counter()
    c = spline(t, bc0(q), q[1:-1], False)[0]
    z = c.copy()
    used = set()
    touched = set()
    trace = []
    radius = np.linalg.norm(partition(name)[0], axis=1).max()
    for it in range(4):
        a = events(name, z, t, o, 8 if key == "SafeN" else 10, stat)
        if not it:
            count = len(a)
        tick = perf_counter()
        if it >= 2 or key == "FullSafe":
            ranges = [[0, n]]
        else:
            ranges = spans(
                [
                    (max(0, l - 1 - it), min(n, h + 1 + it))
                    for l, h in map(lambda r: around(r, t), a)
                ]
            )
        ids = [j for l, h in ranges for j in range(l + 1, h)]
        used.update(ids)
        for l, h in ranges:
            touched.update(range(l, h))
        stat["select_ms"] += 1e3 * (perf_counter() - tick)
        if len(a):
            tick = perf_counter()
            J = np.zeros((n, 6, len(ids)))
            j = 0
            for l, h in ranges:
                J[l:h, :, j : j + h - l - 1] = response(tuple(t[l:h]))
                j += h - l - 1
            # C2 increment with zero endpoint PVA superposed on the existing trajectory.
            stat["setup_ms"] += 1e3 * (perf_counter() - tick)
            tick = perf_counter()
            G = jacobian(a, J)
            ix = merge(a, G, t)
            G = G[ix]
            a = a[ix]
            stat["constraints"] += len(a)
            v = basis(t[:, None] * np.linspace(0, 1, 7), 1) @ z
            drift = (
                np.linalg.norm(v[:, :, :2], axis=2) + radius * abs(v[:, :, 2])
            ).max(1)
            # Heuristic targeting buffer only. Certification always uses the full Bernstein bound.
            rhs = (
                0.093
                + t[a[:, 22].astype(int)] * drift[a[:, 22].astype(int)] / 512
                - a[:, 8]
            )
            scale = np.tile([1.0, 1.0, max(radius, 0.2)], len(ids))
            G = G / scale
            stat["chain_ms"] += 1e3 * (perf_counter() - tick)
            tick = perf_counter()

            def objective(x):
                h = (rhs - G @ x).clip(0)
                return 0.5 * x @ x + 100 * h @ h, x - 200 * h @ G

            sol = minimize(
                objective,
                np.zeros(G.shape[1]),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-0.14, 0.14)] * G.shape[1],
                options=dict(maxiter=20, ftol=1e-10),
            )
            stat["qp_ms"] += 1e3 * (perf_counter() - tick)
            z = z + J @ (sol.x / scale).reshape(-1, 3)
        tick = perf_counter()
        v = gate(name, z, t, o)
        m = stats4(z, t, v)
        stat["verify_ms"] += 1e3 * (perf_counter() - tick)
        stat["verify_calls"] += v[:, 4].sum()
        trace.append(dict(ranges=ranges, lower=m["lower"], dynamic=m["dynamic"]))
        if not it or (valid(m), m["lower"]) > (valid(best), best["lower"]):
            best = m
            stored = z
        if valid(best) and best["lower"] >= 0.09 or not len(a):
            break
    outside = sorted(set(range(n)) - touched)
    assert np.max(abs(stored[outside] - c[outside]), initial=0) == 0
    dt = (perf_counter() - tic) * 1000
    ok = valid(best) and best["lower"] >= 0.09
    return dict(
        key=key,
        ms=dt,
        success=int(ok and dt <= 3000),
        valid=int(ok),
        segments=n,
        active=len(used) * 3,
        reduction=1 - len(used) / (n - 1),
        optimized=len(touched),
        untouched=1 - len(touched) / n,
        global_used=int(len(touched) == n),
        initial_active=count,
        expansions=it,
        queries=stat["sdf"] + stat["verify_calls"],
        reason=(
            "timeout"
            if dt > 3000
            else (
                "ok"
                if ok
                else (
                    "collision"
                    if best["clearance"] <= 0
                    else "dynamics" if best["dynamic"] > 1.000001 else "below90"
                )
            )
        ),
        **best,
        **dict(stat),
    ), dict(trace=trace, coeff=stored)


def compare90(job):
    id, s = job
    rows = []
    tr = {}
    for k in np.random.default_rng(
        int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    ).permutation(["FullSafe", "Safe", "SafeN", "E2", "Fast"]):
        if k in ["Fast", "E2"]:
            r, z = refine(s, k) if k == "Fast" else plan4(s, k)
            if r["lower"] < 0.09:
                if r["success"]:
                    r["reason"] = "below90"
                r["success"] = 0
                r["valid"] = 0
        else:
            r, z = strict(s, k)
        rows.append(dict(id=id, **r))
        tr[k] = z
    name, q, t, o = s
    return id, dict(rows=rows, tr=tr, name=name, q=q, t=t, o=o)


if __name__ == "__main__":
    for name in NAMES:
        world(name)
    jobs = [
        (f"strict_{n}_{d}_{i}", long_scene(n, d, i))
        for n in [20, 50, 100]
        for d in [1, 5, 20, 60]
        for i in range(120, 150)
    ]
    jobs += list(scenes())
    np.random.default_rng(863).shuffle(jobs)
    results = repeat("strict", jobs, compare90, 16)
    save("strict", [r for a in results for r in a["rows"]])
