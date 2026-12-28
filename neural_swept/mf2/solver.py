"""Local block experiment. No ROS state, no persistent active set across evaluations."""

from time import perf_counter
from collections import Counter
from scipy.optimize import minimize
from engine import CFG, F, evaluate, np


def sample(c, dt, N=65, order=0):
    t = np.linspace(0, 1, N)[None, :] * dt[:, None]
    basis = np.stack(
        [
            (
                t ** (k - order) * np.prod(np.arange(k - order + 1, k + 1))
                if k >= order
                else 0 * t
            )
            for k in range(6)
        ],
        2,
    )
    return basis @ c


def verify(scene, q, cfg):
    name, _, dt, o = scene
    v = evaluate(
        name,
        q,
        dt,
        o,
        "all",
        "hard_min",
        "verify",
        steps=cfg["verify_steps"],
        sub=cfg["sub"],
    )
    data = v.r[:, :, 8]
    d = data[:, :, F.d]
    low = d - data[:, :, F.err]
    if (low <= 0).any() and d.min() > 0:
        v = evaluate(
            name,
            q,
            dt,
            o,
            "all",
            "hard_min",
            "verify",
            steps=8 * cfg["verify_steps"],
            sub=cfg["sub"],
        )
        data = v.r[:, :, 8]
        d = data[:, :, F.d]
        low = d - data[:, :, F.err]
    pos, vel, acc = [sample(v.c, dt, 65, k) for k in range(3)]

    def peaks(x):
        return np.linalg.norm(x[:, :, :2], axis=2).max(), abs(x[:, :, 2]).max()

    speed, w = peaks(vel)
    a, alpha = peaks(acc)
    dyn = max(speed / 1.25, w / 2.1, a / 1.55, alpha / 4.5)
    ok = bool(np.isfinite(low).all() and low.min() > 0 and dyn <= 1 + 1e-6)
    return (
        ok,
        dict(
            clearance=d.min(),
            lower_clearance=low.min(),
            collision=int(d.min() <= 0),
            unsafe=int(d.min() < cfg["safe"]),
            dynamics=int(dyn > 1 + 1e-6),
            vmax=speed,
            wmax=w,
            amax=a,
            alphamax=alpha,
            length=np.linalg.norm(np.diff(pos[:, :, :2], axis=1), axis=2).sum(),
            execution=dt.sum(),
            jerk=v.m["jerk"],
        ),
        v,
    )


def feedback(scene, q, group, cfg, v):
    name, _, dt, o = scene
    mode, agg, src = group
    # Failure-only diagnostic replay, excluded from update decisions except for forcing geometry.
    ref = evaluate(
        name, q, dt, o, mode, agg, "audit", steps=cfg["reference_steps"], sub=cfg["sub"]
    )
    actual = evaluate(name, q, dt, o, mode, agg, src, sub=cfg["sub"])
    d = v.r[:, :, 8, F.d]
    inds = np.argwhere(d - v.r[:, :, 8, F.err] <= 0)
    if not len(inds):
        inds = [np.unravel_index(d.argmin(), d.shape)]
    report = []
    for i, j in inds:
        cells = ref.r[i, j, :8]
        chosen = np.flatnonzero(actual.r[i, j, :8, F.selected])
        truth = np.flatnonzero(cells[:, F.d] <= cfg["safe"])
        win = np.flatnonzero(actual.r[i, j, :8, F.best])
        prediction = float(actual.r[i, j, win[0], F.raw]) if win.size else None
        cal = float(actual.r[i, j, win[0], F.cal]) if win.size else None
        report.append(
            dict(
                piece=int(i // cfg["sub"]),
                window=int(i),
                obstacle=int(j),
                regions=truth.tolist(),
                candidates=chosen.tolist(),
                critical=float(dt[: i // cfg["sub"]].sum() + v.r[i, j, 8, F.t]),
                distance=float(d[i, j]),
                prediction=prediction,
                calibrated=cal,
                miss=bool(src != "global" and len(np.setdiff1d(truth, chosen))),
                error=None if prediction is None else float(prediction - d[i, j]),
                prediction_miss=(
                    None if cal is None else bool(cal >= cfg["safe"] > d[i, j])
                ),
                fallback=bool(actual.r[i, j, 8, F.fallback]),
                optimization_failed=True,
            )
        )
    return report


def objective(scene, q, group, cfg):
    name, initial, dt, o = scene
    v = evaluate(name, q, dt, o, *group, **cfg)
    delta = q[1:-1] - initial[1:-1]
    v.cost += cfg["reference"] * (delta**2).sum()
    v.g += 2 * cfg["reference"] * delta
    return v


def mask(scene, cfg):
    # Same first-pass obstacle-adjoint 95% rule for every method; one local block.
    name, q, dt, o = scene
    base = evaluate(
        name,
        q,
        dt,
        o,
        "all",
        "hard_min",
        "global",
        jerk=0,
        dynamic=0,
        steps=cfg["steps"],
        sub=cfg["sub"],
    )
    e = (base.g**2).sum(1)
    if e.sum() < 1e-14:
        return np.arange(len(q) - 2)
    rank = np.argsort(-e)
    return np.sort(rank[np.cumsum(e) - e < 0.95 * e.sum()])


class Deadline(Exception):
    pass


def solve(scene, key, budget, cfg=CFG):
    start = perf_counter()
    elapsed = lambda: 1000 * (perf_counter() - start)
    name, q0, dt, o = scene
    limit = cfg["budget_ms"] if budget == "fixed" else cfg["long_ms"]
    group = cfg["groups"][key]
    q = q0.copy()
    history = []
    errors = []
    cnt = Counter()
    picked = mask(scene, cfg)
    cnt["mask_ms"] = elapsed()
    cnt["selected_points"] = len(picked)
    status = "initial"
    for attempt in range(1 + cfg["repair"]):
        if attempt:
            # All previously missed constraints are included; restart with full-body geometry.
            group = ["all", "hard_min", "global"]
            picked = np.arange(len(q) - 2)
        indices = picked + 1
        last = None
        prev_dir = None
        prev_win = None
        accepted = q.copy()

        def fn(x):
            nonlocal last
            if elapsed() > limit:
                raise Deadline()
            z = q.copy()
            z[indices] = x.reshape(-1, 3)
            v = objective(scene, z, group, cfg)
            cnt["evaluations"] += 1
            cnt.update({k: a for k, a in v.m.items() if k != "jerk"})
            last = (x.copy(), v)
            return v.cost, v.g[picked].ravel()

        def callback(x):
            nonlocal prev_dir, prev_win, accepted
            if last is None or not np.array_equal(x, last[0]):
                fn(x)
            v = last[1]
            step = x - accepted[indices].ravel()
            if prev_dir is not None and step @ prev_dir < 0:
                cnt["reversals"] += 1
            prev_dir = step
            win = v.r[:, :, :8, F.best] + v.r[:, :, :8, F.winner]
            if prev_win is not None:
                cnt["switches"] += np.any(win != prev_win, axis=-1).sum()
            prev_win = win
            accepted[indices] = x.reshape(-1, 3)
            history.append(
                [attempt, v.cost, float(np.linalg.norm(v.g[picked])), elapsed()]
            )

        tick = elapsed()
        try:
            result = minimize(
                fn,
                q[indices].ravel(),
                jac=True,
                method="L-BFGS-B",
                callback=callback,
                options=dict(
                    maxiter=cfg["iterations"],
                    maxls=15,
                    gtol=cfg["gtol"],
                    ftol=1e-10,
                    maxcor=6,
                ),
            )
            status = str(result.message)
            if "ABNORMAL" in status:
                cnt["line_failures"] += 1
            accepted[indices] = result.x.reshape(-1, 3)
        except Deadline:
            status = "deadline"
        cnt["lbfgs_ms"] += elapsed() - tick
        q = accepted
        tick = elapsed()
        ok, metrics, v = verify(scene, q, cfg)
        cnt["verify_ms"] += elapsed() - tick
        if ok:
            break
        cnt["validation_failures"] += 1
        tick = elapsed()
        errors.append(
            dict(
                attempt=attempt,
                q=q.tolist(),
                status=status,
                events=feedback(scene, q, group, cfg, v),
            )
        )
        cnt["diagnostic_ms"] += elapsed() - tick
        if elapsed() >= limit:
            break
    total = elapsed()
    record = dict(
        method=key,
        budget=budget,
        shape=name,
        success=int(ok and total <= limit),
        valid=int(ok),
        timeout=int(total > limit),
        total_ms=total,
        iterations=len(history),
        repairs=attempt,
        status=status,
        converged=int("CONVERGENCE" in status),
        **metrics
    )
    for (
        k
    ) in "mask_ms selected_points evaluations reversals switches line_failures lbfgs_ms verify_ms diagnostic_ms validation_failures bound_ms routing_ms net_ms rows batches exact_ms exact_count fallback_ms fallback_count backward_ms cancel groups bias soft_bound duplicates obstacle minco_ms active".split():
        record[k] = cnt[k]
    record["other_ms"] = total - sum(
        record[k]
        for k in "mask_ms verify_ms diagnostic_ms bound_ms routing_ms net_ms exact_ms fallback_ms backward_ms minco_ms".split()
    )
    return record, dict(q=q.tolist(), history=history, failures=errors)
