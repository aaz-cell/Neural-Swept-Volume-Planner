"""Collision witnesses and six-dimensional trust region subproblems."""

from data3 import *
from collections import Counter
from scipy.optimize import minimize
from scipy import sparse

sys.path.insert(0, str(OUT / "deps"))
import osqp
from time import perf_counter

lib = ct.CDLL(str(OUT / "contacts.so"))
lib.loadNet.argtypes = [ct.c_char_p]
lib.loadNet.restype = ptr
lib.createWorld.argtypes = [ptr]
lib.createWorld.restype = ptr
lib.destroyWorld.argtypes = [ptr]
lib.destroyWorld.restype = None
lib.contacts.argtypes = [ptr, ptr, arr, arr, arr, ct.c_int, arr, arr, arr, arr, arr]
lib.contacts.restype = ct.c_int
model = lib.loadNet(bytes(OUT / "data/E/weights.txt"))
assert model
margin = np.ascontiguousarray(np.loadtxt(OUT / "data/E/margin.txt"))
assert margin.shape == (4,)
meters = "coarse cached pruned candidates rows batches exact hard soft grad_ood domain artificial interior lower_ms feature_ms forward_ms reverse_ms geometry_ms fallback_ms assembly_ms seeded cache_ms body_calls grid_rows".split()


class Oracle:
    def __init__(self, name, dt):
        self.name = name
        self.dt = dt.copy()
        self.world = lib.createWorld(geo(name))
        self.j = np.ascontiguousarray(sensitivity(name, dt))

    def __del__(self):
        if getattr(self, "world", None):
            lib.destroyWorld(self.world)

    def call(self, c, dt, o, opt):
        if (
            len(opt) != 5
            or dt.shape != (3,)
            or not np.isfinite(dt).all()
            or dt.min() <= 0
            or not np.isfinite(o).all()
        ):
            raise ValueError("invalid scene")
        if not np.array_equal(self.dt, dt):
            self.dt = dt.copy()
            self.j = np.ascontiguousarray(sensitivity(self.name, dt))
        buf = np.empty((len(o) * 48, 24))
        times = np.zeros(24)
        if (
            c.shape != (3, 6, 3)
            or self.j.shape != (3, 6, 2)
            or o.shape != (len(o), 2)
            or dt.shape != (3,)
            or not np.isfinite(c).all()
        ):
            raise ValueError("MF3 block mismatch")
        n = lib.contacts(
            self.world,
            model,
            c,
            dt,
            self.j,
            len(o),
            o,
            np.asarray(opt, float),
            margin,
            buf,
            times,
        )
        return buf[:n], times


def dedup(a, how):
    if how == "none" or len(a) < 2:
        return a
    # sorted depth priority; normal and parameter signs are never merged across opposition.
    if how == "exact":
        # Same global point, window endpoint and witness (MF2-style).
        key = np.rint(a[:, [2, 1, 5, 6]] * 1e7).astype(np.int64)
        _, ids = np.unique(key, axis=0, return_index=True)
        return a[np.sort(ids)]
    ix = np.argsort(a[:, 0], kind="stable")
    a = a[ix]
    same = a[:, 2, None] == a[:, 2]
    dt = abs(a[:, 1, None] - a[:, 1])
    dn = (a[:, 5, None] - a[:, 5]) ** 2 + (a[:, 6, None] - a[:, 6]) ** 2
    sim = a[:, 7:9] @ a[:, 7:9].T
    j = a[:, 9:15]
    mag = np.linalg.norm(j, axis=1)
    adj = j @ j.T
    mask = (
        same
        & (dt < 0.025)
        & (dn < 0.015**2)
        & (sim > 0.96)
        & (adj >= 0.97 * np.outer(mag, mag) - 1e-12)
    )
    discard = np.zeros(len(a), bool)
    for i in range(len(a)):
        if not discard[i]:
            discard[i + 1 :] |= mask[i, i + 1 :]
    return a[~discard]


def aggregate(a, method):
    h = np.maximum(0, 0.09 - a[:, 0])
    if not len(h) or not h.max():
        return 0.0, np.zeros(len(a))
    if method == "area":
        w = a[:, 23]
        return 10 * w @ h**2, -20 * w * h
    if method == "guard":
        w = a[:, 23]
        k = h.argmax()
        # Worst-contact anchor plus secondary coverage. Exactly unit strength for a singleton.
        v = 0.5 * w
        v[k] = 1.0
        return 10 * v @ h**2, -20 * v * h
    p = int(method[1:])
    norm = h.max() * np.sum((h / h.max()) ** p) ** (1 / p)
    return 10 * norm**2, -20 * norm * (h / norm) ** (p - 1)


def cancellation(v):
    s = np.linalg.norm(v, axis=1).sum()
    return 1 - np.linalg.norm(v.sum(0)) / s if s > 1e-10 else 0.0


def cfg(
    mode=0,
    physical=False,
    cache=False,
    allcells=False,
    seed=False,
    how="exact",
    agg="p4",
    qp=0,
):
    return ((mode, physical, cache, allcells, seed), how, agg, qp)


METHODS = {
    "M1": cfg(1, allcells=True),
    "M2": cfg(1),
    "M3": cfg(2),
    "M4": cfg(physical=True, how="cluster", agg="p2"),
    "M5": cfg(physical=True, how="cluster"),
    "M6": cfg(physical=True, how="cluster", qp=2),
    "M7": cfg(physical=True, cache=True, how="cluster"),
    "M8": cfg(2, True, True, how="cluster", qp=2),
    "Local": cfg(),
    "Grid": cfg(3),
    "Seed": cfg(2, seed=True),
    "QGeom": cfg(0, True, True, how="cluster", qp=2),
    "QNet": cfg(1, True, True, how="cluster", qp=2),
    "SQP": cfg(0, True, True, how="cluster", qp=8),
    "NoDedup": cfg(physical=True, how="none"),
    "Edge": cfg(physical=True),
    "Raw": cfg(how="none"),
    "Area": cfg(agg="area"),
    "Guard": cfg(agg="guard"),
    **{"P" + str(p): cfg(agg="p" + str(p)) for p in [2, 6, 8, 16]},
}


def smooth(scene, q):
    name, q0, dt, _ = scene
    v = evaluate(name, q, dt, [], "all", "hard_min", "global")
    diff = q[1:-1] - q0[1:-1]
    return v.cost + 0.55 * np.sum(diff**2), v.g.ravel() + 1.1 * diff.ravel(), v.c


def qp_step(a, g, radius, sens, dt, c=None):
    # Slack-elastic rows for every distinct collision, with the exact jerk Hessian.
    t0 = perf_counter()
    J = a[:, 9:15]
    rhs = 0.09 - a[:, 0]
    # Also linearize the 7-point MF2 velocity/acceleration penalties near their limits.
    if c is not None:
        for order, linear, angular in [(1, 1.25, 2.1), (2, 1.55, 4.5)]:
            t = dt[:, None, None] * np.linspace(0, 1, 7)[None, :, None]
            powers = np.arange(6)
            b = t ** np.maximum(0, powers - order) * (
                powers if order == 1 else powers * (powers - 1)
            )
            v = (b @ c).reshape(-1, 3)
            phi = (b @ sens).reshape(-1, 2)
            for j, limit in [(slice(0, 2), linear), (slice(2, 3), angular)]:
                length = np.linalg.norm(v[:, j], axis=1)
                use = length > 0.8 * limit
                if not use.any():
                    continue
                direction = np.zeros_like(v[use])
                direction[:, j] = -v[use, j] / length[use, None]
                J = np.vstack(
                    [J, (phi[use, :, None] * direction[:, None, :]).reshape(-1, 6)]
                )
                rhs = np.r_[rhs, length[use] - limit]
    n = len(J)
    U = np.zeros((2, 2))
    for S, T in zip(sens, dt):
        D = S[3:] * np.array([6, 24, 60])[:, None]
        powers = np.add.outer(np.arange(3), np.arange(3)) + 1
        U += D.T @ (T**powers / powers) @ D
    H = 1.1 * np.eye(6) + 0.0003 * np.kron(U, np.eye(3))
    P = sparse.block_diag([H, 160 * sparse.eye(n)], format="csc")
    A = sparse.vstack(
        [sparse.hstack([J, sparse.eye(n)]), sparse.eye(6 + n)], format="csc"
    )
    s = osqp.OSQP()
    s.setup(
        P=sparse.triu(P, format="csc"),
        q=np.r_[g, np.zeros(n)],
        A=A,
        l=np.r_[rhs, np.full(6, -radius), np.zeros(n)],
        u=np.r_[np.full(n, np.inf), np.full(6, radius), np.full(n, np.inf)],
        eps_abs=1e-5,
        eps_rel=1e-5,
        max_iter=3000,
        rho=10,
        adaptive_rho_interval=25,
        verbose=False,
    )
    t1 = perf_counter()
    r = s.solve(raise_error=False)
    t2 = perf_counter()
    valid = r.info.status_val in (1, 2) and np.isfinite(r.x).all()
    return (r.x if valid else None), 1000 * (t1 - t0), 1000 * (t2 - t1), r.info.status


class Timeout(Exception):
    pass


def plan(scene, key, budget, primary_steps=60):
    start = perf_counter()

    def elapsed():
        return 1e3 * (perf_counter() - start)

    opt, how, agg, rounds = METHODS["Local" if key in ("E0", "E8") else key]
    name, q0, dt, o = scene
    q = q0.copy()
    limit = {"fixed": 35, "medium": 100, "long": 3000}[budget]
    cnt = Counter()
    stats = np.zeros(24)
    oracle = Oracle(name, dt)
    chosen = mask(scene, CONFIG) + 1
    cnt["mask_ms"] = elapsed()
    trace = dict(history=[], updates=[], failures=[])

    def check():
        if elapsed() >= limit:
            raise Timeout()

    def evaluate3(z, options=opt):
        tic = elapsed()
        val, g, c = smooth(scene, z)
        cnt["smooth_ms"] += elapsed() - tic
        a, costs = oracle.call(c, dt, o, options)
        stats[:] += costs
        cnt["evaluations"] += 1
        tick = elapsed()
        cnt["contacts"] += len(a)
        cnt["cuts"] += sum(a[:, 4] < 0)
        b = dedup(a, how)
        cnt["removed"] += len(a) - len(b)
        loss, f = aggregate(b, agg)
        gj = b[:, 9:15] * f[:, None]
        if len(b) > 1:
            cnt["multi"] += 1
            cnt["support_cancel"] += cancellation(gj)
            cnt["pose_cancel"] += cancellation(b[:, 15:18] * f[:, None])
        cnt["agg_ms"] += elapsed() - tick
        return val + loss, g + gj.sum(0), b, g, c

    def validate(z):
        tick = elapsed()
        ok, metrics, v = verify(scene, z, CONFIG)
        cnt["verify_ms"] += elapsed() - tick
        return ok, metrics, v

    def lbfgs(indices, repair):
        nonlocal q, status
        prev = None
        last = None
        accepted = q.copy()

        def fn(x):
            nonlocal last
            check()
            z = q.copy()
            z[indices] = x.reshape(-1, 3)
            if repair or key in ("E0", "E8"):
                v = objective(
                    scene, z, CONFIG["groups"]["E0" if repair else key], CONFIG
                )
                value, grad = v.cost, v.g
                if repair:
                    cnt["repair_evals"] += 1
                    cnt["repair_exact"] += v.m["exact_count"]
                else:
                    cnt["evaluations"] += 1
                    stats[6] += v.m["exact_count"]
            else:
                value, g, _, _, _ = evaluate3(z)
                grad = g.reshape(-1, 3)
            last = (x.copy(), value)
            return value, grad[indices - 1].ravel()

        def cb(x):
            nonlocal prev
            if last is None or not np.array_equal(last[0], x):
                fn(x)
            step = x - accepted[indices].ravel()
            if prev is not None and prev @ step < 0:
                cnt["reversals"] += 1
            prev = step
            accepted[indices] = x.reshape(-1, 3)
            trace["history"].append([int(repair), last[1], elapsed()])

        tick = elapsed()
        try:
            r = minimize(
                fn,
                q[indices].ravel(),
                jac=True,
                method="L-BFGS-B",
                callback=cb,
                options=dict(
                    maxiter=60 if repair else primary_steps,
                    maxls=15,
                    gtol=1e-5,
                    ftol=1e-10,
                    maxcor=6,
                ),
            )
            status = str(r.message)
            cnt["line_failures"] += int("ABNORMAL" in status)
            accepted[indices] = r.x.reshape(-1, 3)
        except Timeout:
            status = "deadline"
        q = accepted
        cnt["repair_ms" if repair else "lbfgs_ms"] += elapsed() - tick

    def merit(z):
        tick = elapsed()
        v = objective(scene, z, ["all", "hard_min", "global"], CONFIG | dict(steps=128))
        cnt["qp_check_ms"] += elapsed() - tick
        cnt["check_exact"] += v.m["exact_count"]
        # Reference score uses the whole body, never the local model.
        return v.cost + 7 * v.m["obstacle"] + 9 * v.m["dynamic"], v.m["obstacle"]

    status = "SQP"
    if key not in ("SQP", "SQPnet"):
        lbfgs(chosen, False)
    ok, metrics, v = validate(q)
    initial = ok
    if rounds and elapsed() < limit and (not ok or metrics["clearance"] < 0.09):
        radius = 0.07
        cnt["qp_try"] = 1
        score, oldcost = merit(q)
        for step in range(rounds):
            if elapsed() >= limit:
                break
            _, _, a, g, c = evaluate3(q)
            if not len(a):
                break
            xx, build, solve_ms, msg = qp_step(a, g, radius, oracle.j, dt, c)
            cnt["qp_build_ms"] += build
            cnt["qp_solve_ms"] += solve_ms
            cnt["qp_calls"] += 1
            info = dict(
                status=msg, radius=radius, worst=float(a[:, 0].min()), accepted=False
            )
            if step == 0:
                trace["linearization"] = dict(
                    q=q.copy(), rows=a[:, 0:19].copy(), smooth=g.copy()
                )
            trace["updates"].append(info)
            if xx is None or np.abs(xx[:6]).max() > radius + 0.0002:
                cnt["qp_fail"] += 1
                radius *= 0.5
                continue
            info.update(
                delta=xx[:6].tolist(),
                slack=float(xx[6 : 6 + len(a)].max()),
                dynamic_slack=float(xx[6 + len(a) :].max(initial=0)),
                rows=len(a),
            )
            cnt["slack_sum"] += info["slack"]
            cnt["large_slack"] += info["slack"] > 0.09
            z = q.copy()
            z[1:3] += xx[:6].reshape(2, 3)
            newscore, newcost = merit(z)
            ok2, metrics2, v2 = validate(z)
            info.update(old=oldcost, new=newcost, valid=ok2)
            if (
                newscore < score - 1e-9
                and newcost <= oldcost + 1e-8
                and (ok2 or not ok)
            ):
                cnt["qp_accepted"] += 1
                cnt["qp_down"] += newcost < oldcost - 1e-8
                info["accepted"] = True
                q, ok, metrics, v = z, ok2, metrics2, v2
                score, oldcost = newscore, newcost
                radius = min(0.15, 1.4 * radius)
            else:
                radius *= 0.5
            if radius < 0.003:
                break
    cnt["qp_recovered"] = int(not initial and ok)
    if not ok:

        def failure():
            data = v.r[:, :, 8]
            i, j = np.unravel_index(data[:, :, 10].argmin(), data.shape[:2])
            trace["failures"].append(
                dict(
                    q=q,
                    window=int(i),
                    obstacle=int(j),
                    distance=float(data[i, j, 10]),
                    dynamics=metrics["dynamics"],
                )
            )

        failure()
        if elapsed() < limit:
            cnt["repairs"] = 1
            lbfgs(np.array([1, 2]), True)
            ok, metrics, v = validate(q)
            if not ok:
                failure()
    total = elapsed()
    trace["q"] = q
    record = dict(
        method=key,
        budget=budget,
        shape=name,
        success=int(ok and total <= limit),
        valid=int(ok),
        timeout=int(total > limit),
        initial_valid=int(initial),
        total_ms=total,
        iterations=len(trace["history"]),
        status=status,
        converged=int("CONVERGENCE" in status),
        **metrics,
        **dict(zip(meters, stats))
    )
    for (
        k
    ) in "evaluations smooth_ms mask_ms agg_ms verify_ms contacts cuts removed multi support_cancel pose_cancel line_failures reversals lbfgs_ms repair_ms repair_exact repair_evals qp_try qp_build_ms qp_solve_ms qp_check_ms qp_calls qp_fail qp_accepted qp_down qp_recovered slack_sum large_slack check_exact repairs".split():
        record[k] = cnt[k]
    record["total_exact"] = record["exact"] + cnt["repair_exact"] + cnt["check_exact"]
    return record, trace
