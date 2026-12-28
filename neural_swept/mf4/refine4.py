"""Second linearization at the candidate, still relative to the original PVA block."""

from compact import *


def refine(s, key):
    name, q, t, o = s
    stat = Counter()
    tic = perf_counter()
    c = spline(t, bc0(q), q[1:-1], False)[0]
    method = 8 if key.endswith("N") else 12 if key.endswith("Q") else 10
    current = c.copy()
    used = set()
    changed = set()
    history = []
    n = len(t)
    for it in range(2):
        a = events(name, current, t, o, method, stat)
        if not it:
            count = len(a)
            ranges = (
                spans(
                    [
                        (max(0, l - 1), min(n, h + 1))
                        for l, h in map(lambda r: around(r, t), a)
                    ]
                )
                if not key.startswith("Full")
                else [[0, n]]
            )
        if not len(a) or a[:, 8].min() >= 0.09:
            break
        if it:
            # d(x1)+g(x1)(x-x1) = [d(x1)-g(x1)(x1-x0)] + g(x1)(x-x0)
            idx = a[:, 22].astype(int)
            shift = (basis(a[:, 7])[:, None, :] @ (current - c)[idx])[:, 0]
            a[:, 8] -= np.sum(a[:, 13:16] * shift, axis=1)
            if not key.startswith("Full"):
                ranges = spans(
                    ranges
                    + [
                        (max(l - 1, 0), min(h + 1, n))
                        for l, h in map(lambda r: around(r, t), a)
                    ]
                )
        trial, ids, pred = step(c, t, a, ranges, stat)
        if "Fast" in key:
            used.update(ids)
            for l, h in ranges:
                changed.update(range(l, h))
            current = trial
            history.append(dict(ranges=ranges, pred=pred))
            continue
        used.update(ids)
        for l, h in ranges:
            changed.update(range(l, h))
        # Retain first iterate if it has better true minimum clearance and is admissible.
        tick = perf_counter()
        v = gate(name, trial, t, o)
        m = stats4(trial, t, v)
        stat["verify_ms"] += (perf_counter() - tick) * 1e3
        stat["verify_calls"] += v[:, 4].sum()
        accept = not it or (valid(m), m["lower"]) > (valid(best), best["lower"])
        history.append(
            dict(ranges=ranges, pred=pred, lower=m["lower"], accepted=accept)
        )
        if accept:
            current, best = trial, m
    if not history or "Fast" in key:
        tick = perf_counter()
        v = gate(name, current, t, o)
        best = stats4(current, t, v)
        stat["verify_ms"] += (perf_counter() - tick) * 1e3
        stat["verify_calls"] += v[:, 4].sum()
    direct = valid(best)
    if not direct:
        tick = perf_counter()
        b = Block(name, c, t, o, q[1:-1], -2, stat)
        hist = {}
        current, _ = optimize(b, policy["Screen"], stat, hist, float("inf"))
        stat["repair_ms"] += (perf_counter() - tick) * 1e3
        used.update(range(1, n))
        changed.update(range(n))
        tick = perf_counter()
        v = gate(name, current, t, o)
        best = stats4(current, t, v)
        stat["verify_ms"] += (perf_counter() - tick) * 1e3
        stat["verify_calls"] += v[:, 4].sum()
    assert np.max(abs((current - c)[sorted(set(range(n)) - changed)]), initial=0) == 0
    elapsed = (perf_counter() - tic) * 1e3
    ok = valid(best)
    return dict(
        key=key,
        ms=elapsed,
        success=int(ok and elapsed <= 3000),
        valid=int(ok),
        segments=n,
        active=3 * len(used),
        reduction=1 - len(used) / (n - 1),
        optimized=len(changed),
        untouched=1 - len(changed) / n,
        initial_active=count,
        repair=int(not direct),
        global_used=int(len(changed) == n),
        queries=stat["sdf"] + stat["verify_calls"],
        reason=(
            "timeout"
            if elapsed > 3000
            else (
                "ok"
                if ok
                else (
                    "collision"
                    if best["clearance"] <= 0
                    else "dynamics" if best["dynamic"] > 1.000001 else "uncertified"
                )
            )
        ),
        **best,
        **dict(stat),
    ), dict(trace=history, coeff=current)


def compare(job):
    id, s = job
    name, q, t, o = s
    rec = []
    tr = {}
    for k in np.random.default_rng(
        int(hashlib.sha256(id.encode()).hexdigest()[:8], 16)
    ).permutation(
        ["Screen", "E2", "Joint", "Patch", "PatchN", "Full2", "Patch2", "Patch2N"]
    ):
        if k in policy:
            r, z = plan4(s, k)
        elif "2" in k:
            r, z = refine(s, k)
        else:
            r, z = compact(s, k)
        rec.append(dict(id=id, **r))
        tr[k] = z
    return id, dict(rows=rec, tr=tr, name=name, q=q, t=t, o=o)


def confirm():
    for n in [20, 50, 100]:
        for d in [1, 5, 20, 60]:
            for i in range(60, 90):
                yield f"confirm_{n}_{d}_{i}", long_scene(n, d, i)


if __name__ == "__main__":
    for name in NAMES:
        world(name)
    jobs = list(confirm()) + list(scenes())
    np.random.default_rng(948).shuffle(jobs)
    rows = repeat("confirm", jobs, compare, 16)
    save("confirm", [r for a in rows for r in a["rows"]])
