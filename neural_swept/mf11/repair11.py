"""Exchange of exact solid witnesses and clamped MINCO updates."""

from solid11 import *
from block import joints
from correct11 import smoothing, dynamics
import strip11
from dataclasses import dataclass, replace, asdict

now = time.perf_counter


def ms(t0):
    return 1000 * (now() - t0)


@dataclass(frozen=True)
class Config:
    name: str = "solid"
    bins: int = 6
    neighbors: int = 3
    refine: int = 0
    merge: float = 0.32
    target: float = 0.106
    band: float = 0.145
    trust: float = 0.22
    sweeps: int = 24
    reg: float = 0.002
    feedback: bool = False
    cache: int = 0
    steps: int = 8
    cap: float = 35.0
    quota: float = np.inf
    yaw: float = 1.0
    pending: bool = False
    smooth: float = 0.0
    dynrow: bool = False
    pointgate: bool = False
    seed: str = "none"
    seed_at: int = 0
    gate: int = 0
    mask: str = "all"


def cfg(method, **kw):
    c = Config(name=method)
    if method == "solid":
        pass
    elif method == "exchange":
        c = replace(c, feedback=True)
    elif method == "cut":
        c = replace(c, feedback=True, cache=16, refine=2)
    elif method in ("pending", "regular", "balanced", "paired"):
        c = replace(
            c,
            feedback=True,
            cache=16,
            refine=2,
            pending=True,
            smooth=0.0 if method == "pending" else 0.85,
            dynrow=method in ("balanced", "paired"),
            pointgate=method == "paired",
        )
    elif method in ("ribbon", "side", "escape", "soft"):
        c = replace(
            c,
            feedback=True,
            cache=16,
            refine=2,
            pending=True,
            seed=method,
            seed_at=3 if method == "escape" else 0,
        )
    elif method in ("prune", "planes", "plane_side"):
        c = replace(
            cfg("side" if method == "plane_side" else "pending"),
            name=method,
            gate=1 if method == "prune" else 2,
        )
    elif method.startswith("active_"):
        c = replace(cfg("prune"), name=method, mask=method[7:])
    elif method.startswith("strip_"):
        c = replace(cfg("side"), name=method, gate=1, seed=method)
    elif method.startswith("fast_"):
        c = replace(cfg("prune"), name=method)
    else:
        raise KeyError(method)
    return replace(c, **kw)


def metrics(c, t):
    return stats4(c, t, np.zeros((len(t), 5)))


def dynamic_ok(m):
    return (
        np.isfinite(list(m.values())).all()
        and m["dynamic"] <= 1.000001
        and m["join"] < 1e-7
    )


def audit(grid, sc, c):
    name, q, t, o = sc
    ep = joints(c, t)
    if (
        np.max(abs(ep[0, -1] - bc0(q)[3:])) > 1e-7
        or np.max(abs(ep[1, 0] - bc0(q)[:3])) > 1e-7
    ):
        return "pva", {}
    if grid is None:
        v = legacy.evaluate5(sc, c, collections.Counter())
        return legacy.reason(v), v
    v = metrics(c, t)
    if not dynamic_ok(v):
        return "dynamic", v
    body = partition(name)[0]
    # Optional compiled evaluation of both complete MF10 temporal schedules.
    if getattr(type(grid), "review_trajectory", None) is not None:
        why, lo, hi, n = grid.review_trajectory(body, c, t)
        v.update(clearance=hi, lower=lo, geos_calls=n)
        return why, v
    why, lo, hi, n = certify(grid, body, c, t)
    v.update(clearance=hi, lower=lo, geos_calls=n)
    if why == "ok":
        try:
            old.audit_grid(grid, body, c, t)
        except AssertionError:
            return "independent", v
    return why, v


def refresh(s, c, h):
    if not len(h):
        return np.empty((0, 13))
    p = (basis(h[:, TIME])[:, None, :] @ c[h[:, SEG].astype(int)])[:, 0]
    a = s.query(p, 0.2)
    a[:, TIME:] = h[:, TIME:]
    return a[a[:, ENTITY] != -10]


def step(c, t, J, s, h, conf, prior=None, j=0):
    G = adjoint(h, J, s.radius)
    scale = np.array([1.0, 1.0, conf.yaw])
    b = conf.target - h[:, DIST]
    r = np.repeat(np.minimum(conf.trust, 0.075 * np.minimum(t[:-1], t[1:]) ** 2), 3)
    weight = np.tile(scale, len(t) - 1)
    if conf.dynrow:
        lin, rhs = dynamics(c, t, J, s)
        if lin:
            G = np.vstack([G] + lin)
            b = np.concatenate([b] + rhs)
    if conf.smooth and j < 3 and prior is None:
        prior = smoothing(c, t, J, s, conf.smooth * 0.5**j) / weight
    oracle = 0.0
    sel = np.arange(len(G))
    if conf.mask != "all" and len(h) > 0:
        from activity11 import subsets

        a = d = None
        if conf.mask in ("dual", "binding"):
            tic = now()
            a, d, _ = solve_qp(G, b, r, conf.reg, conf.sweeps)
            oracle = ms(tic)
        sel = subsets(h, G, b, r, conf.mask, a, d, 1900 + j)
    z, dual, iterations = solve_qp(
        G[sel] * weight, b[sel], r / weight, conf.reg, conf.sweeps, prior
    )
    z *= weight
    dq = z.reshape(-1, 3) / [1.0, 1.0, s.radius]
    return c + J @ dq, dict(
        rows=len(sel),
        oracle_ms=oracle,
        inner=iterations,
        active=int((dual > 1e-7).sum()),
        step_norm=np.linalg.norm(z),
        pred=np.min(h[:, DIST] + G[: len(h)] @ z, initial=conf.band),
    )


def points(sc, c):
    # Re-execute the original point G5 and its pending fallback without fabricating a trajectory change.
    from gate7 import lib7, world, gate5

    n, q, t, o = sc
    v = np.zeros((len(t), 7))
    lib7.gate7(world(n), len(t), np.ascontiguousarray(c), t, len(o), o, 5, v)
    cost = v[:, 4].sum()
    pending = (v[:, 1] < SAFE) & (v[:, 0] >= SAFE)
    if pending.any() and not v[:, 3].any():
        v[pending, :5] = gate5(n, c[pending], t[pending], o)
        cost += v[pending, 4].sum()
    return v[:, 1].min() >= SAFE, cost


def repair(grid, sc, conf, trace=None):
    if conf.name.startswith("fast_"):
        from exchange11 import plan

        return plan(grid, sc, conf, trace)
    start = now()
    name, q, t, o = sc
    body = partition(name)[0]
    s = Solid(body, grid, None if grid is not None else o, conf.gate)
    n = len(t)
    stats = collections.Counter()
    c = coeff(q, t)
    J = control(t)
    status = "witness"
    z0 = s.query(q[[0, -1]], 0.1)
    cuts = np.empty((0, 13))
    low = high = None
    if z0[:, DIST].min() < SAFE:
        status = "endpoint"
    elif n < 2:
        status = "fixed"
    else:
        for j in range(conf.steps + 1):
            if ms(start) > conf.cap:
                status = "timeout"
                break
            if s.counts()["pairs"] > conf.quota:
                status = "query"
                break
            toi = now()
            h = contacts(
                s, c, t, conf.band, conf.bins, conf.neighbors, conf.refine, conf.merge
            )
            if len(cuts):
                h = np.vstack((h, refresh(s, c, cuts)))
            stats["events_ms"] += ms(toi)
            d = h[:, DIST].min(initial=conf.band)
            status = "overlap" if d < 0 else "witness"
            if trace is not None:
                trace.append(dict(i=j, c=c.copy(), h=h.copy(), d=d))
            if d >= SAFE or j == conf.steps:
                tic = now()
                if conf.pointgate:
                    point, used = points(sc, c)
                    stats["point_checks"] += 1
                    stats["point_calls"] += used
                    if point:
                        stats["point_ok"] += 1
                code, w, proofdata, _ = s.check(c, t)
                if conf.pointgate and point:
                    if code == 0:
                        stats["point_leak"] += 1
                    if code < 0:
                        stats["point_pending"] += 1
                    if stats["point_ok"] == 1:
                        stats["first_leak"] = int(code == 0)
                        stats["first_undecided"] = int(code < 0)
                    stats["last_leak"] = int(code == 0)
                if conf.pointgate and not point and code == 1:
                    status = "point_unresolved"
                    break
                stats["area_checks"] += 1
                stats["area_ms"] += ms(tic)
                if code == 1:
                    tic = now()
                    quality = metrics(c, t)
                    stats["dyn_ms"] += ms(tic)
                    status = "ok" if dynamic_ok(quality) else "dynamics"
                    low, high = proofdata[:2]
                    break
                if code < 0:
                    status = "unresolved"
                    if not conf.pending or code == -2 or j == conf.steps:
                        break
                    stats["pending_cuts"] += 1
                status = "witness" if w[DIST] >= 0 else "overlap"
                stats["new_witness"] += 1
                if trace is not None:
                    trace[-1]["witness"] = w.copy()
                if not conf.feedback or j == conf.steps:
                    break
                h = np.vstack((w, h))
                if conf.cache:
                    if len(cuts):
                        ix = (cuts[:, SEG] == w[SEG]) & (
                            abs(cuts[:, TIME] - w[TIME]) < 0.001
                        )
                        cuts = cuts[~ix]
                    cuts = np.vstack((w, cuts))[: conf.cache]
            if j == conf.steps:
                break
            if ms(start) > conf.cap:
                status = "timeout"
                break
            tic = now()
            if conf.seed != "none" and j == conf.seed_at:
                if conf.seed.startswith("strip_"):
                    seed, score = strip11.prior(s, q, conf.seed[6:], stats)
                else:
                    seed, score = ribbon(s, q, global_frame=conf.seed == "side")
                if conf.seed == "soft":
                    seed[1:-1] = 0.75 * seed[1:-1] + 0.125 * (seed[:-2] + seed[2:])
                if np.linalg.norm(seed - q) > 1e-6:
                    c = coeff(seed, t)
                    stats["ribbon_ms"] += ms(tic)
                    stats["steps"] += 1
                    cuts = np.empty((0, 13))
                    if trace is not None:
                        trace[-1]["ribbon"] = score
                    continue
            c, st = step(c, t, J, s, h, conf, j=j)
            stats["qp_ms"] += ms(tic)
            stats["constraints"] += len(h)
            stats["steps"] += 1
            stats["inner"] += st["inner"]
            stats["active"] += st["active"]
            stats["rows"] += st["rows"]
            stats["oracle_ms"] += st["oracle_ms"]
            if trace is not None:
                trace[-1].update(st)
            if st["step_norm"] < 1e-9:
                status = "stalled"
                break
    counts = s.counts()
    latency = ms(start)
    if counts["pairs"] + stats["point_calls"] > conf.quota:
        status = "query"
    if latency > conf.cap:
        status = "timeout"
    result = dict(
        ms=latency,
        over=max(0.0, latency - conf.cap),
        reason=status,
        success=int(status == "ok"),
        wrong=0,
        audit_ms=0.0,
        queries=counts["pairs"] + int(stats["point_calls"]),
        area_lower=low,
        area_upper=high,
        **counts,
        **{
            k: stats[k]
            for k in "steps constraints active inner events_ms area_checks area_ms dyn_ms new_witness qp_ms ribbon_ms rows oracle_ms oracle_pairs passes touched pending_cuts point_checks point_calls point_ok point_leak first_leak first_undecided last_leak point_pending".split()
        }
    )
    if status == "ok":
        tic = now()
        outcome, v = audit(grid, sc, c)
        result.update(v, audit_ms=ms(tic))
        if outcome != "ok":
            result.update(
                success=0,
                reason="audit_" + outcome,
                wrong=int(
                    outcome in ["collision", "below90", "witness", "independent"]
                ),
            )
    return result, c if result["success"] else None
