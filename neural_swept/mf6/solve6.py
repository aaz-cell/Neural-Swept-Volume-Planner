from state6 import *


def elapsed(start):
    return (now() - start) * 1e3


def trigger(rule, k, h, hard, stalled, remaining):
    if rule == 0:
        return False
    if rule == 1:
        return k == 0
    if rule == 2:
        return True
    if rule == 3:
        return (h[:, 5] == 0).any()
    if rule == 4:
        return hard
    if rule == 5:
        return stalled
    return remaining > 2 and (
        stalled or hard and len(h) >= 5 and np.mean(h[:, 5] == 0) > 0.3
    )


def run6(
    scene,
    key="M0",
    outer=3,
    inner=10,
    limit=3000,
    predict=None,
    record=False,
    teach=False,
    mode=None,
):
    name, q, t, o = scene
    start = now()
    s = Counter()
    history = None
    trace = []
    first = False
    if mode is None:
        mode = "inc" if key in ("M6", "M7", "M8") else ""
    if key in ("RowPD", "Diag", "Guard", "Row4"):
        mode = "coarse"
    cfg = {
        "Guard": ("N4", 2),
        "M2": ("N1", 1),
        "M3": ("N2", 1),
        "M4": ("N2", 2),
        "M5": ("N2", 6),
        "M7": ("N2", 2),
        "M8": ("N3", 6),
        "Aug": ("Aug", 2),
    }
    model, rule = cfg.get(
        key,
        (
            (key, 2)
            if key.startswith("N")
            else (
                ("N2", int(key[1]))
                if key.startswith("A") and key[1:].isdigit()
                else ("", 0)
            )
        ),
    )
    if key in ["Dual", "Primal", "KKT", "Gap"]:
        model, rule = key, 2
    track = record or rule or key in ["M1", "PD5", "PD6", "O4", "History"]
    tic = now()
    c = spline(t, bc0(q), q[1:-1], False)[0]
    s["minco_ms"] = elapsed(tic)
    tic = now()
    cache = Cache(scene, c, s, mode)
    s["verify_ms"] = elapsed(tic)

    def extract(z):
        tic = now()
        a = events(name, z, t, o, 10, s)
        s["events_ms"] += elapsed(tic)
        s["extract"] += 1
        return a

    def verify(z):
        tic = now()
        v = cache.verify(z)
        m = stats4(z, t, v)
        s["check_calls"] += v[:, 4].sum()
        s["verify_ms"] += elapsed(tic)
        return m

    a = extract(c)
    lift = Lift(t, windows(a, t, 1))
    R = cache.R
    loss = lambda rows: np.linalg.norm((0.09 - rows[:, 8]).clip(0))
    scale = np.tile([1, 1, R], len(lift.ids))
    trust = 1.0
    stalled = False
    m = None
    initial_count = len(a)
    conflict = bool(len(a) > 1 and np.linalg.norm(a[:, 11:13].mean(0)) < 0.65)
    for k in range(outer):
        if elapsed(start) > limit:
            break
        if not len(a) or a[:, 8].min() >= 0.09:
            m = verify(c)
            if reason(m) == "ok" or not len(a):
                break
        tic = now()
        G = lift.grad(a)
        ix = merge(a, G, t)
        e = a[ix]
        G = G[ix] / scale
        b = 0.096 - e[:, 8]
        r = trust * np.repeat(
            np.minimum(0.16, 0.055 * np.minimum(t[lift.ids - 1], t[lift.ids]) ** 2), 3
        )
        s["jac_ms"] += elapsed(tic)
        s["outer"] += 1
        s["contacts"] += len(b)
        tic = now()
        h, links = match(e, G, t, history) if track else (np.zeros((len(b), 6)), None)
        s["matched"] += np.count_nonzero(h[:, 5])
        s["confidence"] += h[:, 5].sum()
        if k and track:
            s["new"] += sum(links < 0)
        s["match_ms"] += elapsed(tic)
        tic = now()
        an = analytic(G, b)
        warm = 0.85 * h[:, 5] * h[:, 0] + (1 - h[:, 5]) * an
        hard = len(b) > 1 and np.linalg.norm(e[:, 11:13].mean(0)) < 0.65
        use = trigger(rule, k, h, hard, stalled, limit - elapsed(start))
        oracle = (
            key in ["PD1", "O6", "O8"] or key == "O5" and not k or key == "O7" and hard
        )
        y = warm if key in ["M1", "M8", "O4", "PD6", "History", "N3"] else an
        if key == "PD5":
            y = np.where(h[:, 5] > 0, h[:, 0], an)
        if key in ["PD2", "PD3", "O0"]:
            y = np.zeros_like(b)
        s["decision_ms"] += elapsed(tic)
        X = pred = teacher = None
        if record or use:
            tic = now()
            X = features(c, t, e, G, b, r, R, h)
            s["feature_ms"] += elapsed(tic)
        if oracle or teach:
            tic = now()
            zs, ys, iterations = exact(G, b, r)
            dur = elapsed(tic)
            s["oracle_ms"] += dur
            teacher = dict(
                ys=ys, zs=zs, xi=ys / rho, oracle_ms=dur, iterations=iterations
            )
            if oracle:
                y = ys
        if use:
            tic = now()
            s["network"] += 1
            pred = predict(model, X, G, an, warm)
            if (
                np.isfinite(pred).all()
                and pred.min() >= 0
                and pred.max() < 1000
                and dual(G, b, r, pred) >= dual(G, b, r, y)
                and (
                    key != "Guard"
                    or primal(G, b, recover(G, pred, r))
                    <= primal(G, b, recover(G, y, r))
                )
            ):
                y = pred
                s["chosen"] += 1
            else:
                s["fallback"] += 1
            s["net_ms"] += elapsed(tic)
        tic = now()
        if key in ("RowPD", "Row4") and not k:
            y = b.clip(0) / np.maximum((G * G).sum(1), 0.01)
            z = recover(G, y, r)
            steps = 0
        elif key in ("RowPD", "Row4", "Diag", "Guard"):
            y, steps = diagonal(G, b, r, y, inner)
            z = recover(G, y, r)
        elif key == "PD0":
            z = correct(G, b, r, s)
            y = rho * (b - G @ z).clip(0)
            steps = 0
        else:
            y, steps = pg(
                G, b, r, y, 0 if oracle and key != "O8" else inner, key != "PD2"
            )
            z = recover(G, y, r)
        s["dual_ms"] += elapsed(tic)
        s["inner"] += steps
        d = residual(G, b, r, y, z)
        s["kkt"] += d["kkt"]
        s["gap"] += d["gap"]
        tic = now()
        trial = lift.add(c, (z / scale).reshape(-1, 3))
        s["minco_ms"] += elapsed(tic)
        # Old extrema may disprove feasibility, never establish it.
        hit = False
        if mode == "inc" and loss(a) > 0:
            tic = now()
            v = a[a[:, 8].argmin()]
            j = int(v[22])
            hit = (
                native.witness6(world(name), trial[j], t[j], v[7], o[int(v[0])]) < 0.09
            )
            s["extra"] += 1
            s["probes"] += 1
            s["hits"] += int(hit)
            s["verify_ms"] += elapsed(tic)
        new = extract(trial)
        before, after = loss(a), loss(new)
        reject = after > before * 1.15 + 1e-5
        if history is not None and z @ history[4] < -0.5 * np.linalg.norm(
            z
        ) * np.linalg.norm(history[4]):
            s["osc"] += 1
        if record:
            audit = evaluate5(scene, trial, Counter())
            trace.append(
                dict(
                    k=k,
                    c=c,
                    q=np.vstack([c[:, 0], q[-1]]),
                    e=e,
                    ids=lift.ids,
                    G=G,
                    b=b,
                    r=r,
                    h=h,
                    links=links,
                    X=X,
                    y=y,
                    z=z,
                    pred=pred,
                    teacher=teacher,
                    trial=trial,
                    accepted=not reject,
                    new=new,
                    before=before,
                    after=after,
                    clearance=audit["clearance"],
                    lower=audit["lower"],
                    **d
                )
            )
        stalled = after >= 0.95 * before
        s["stalls"] += int(stalled)
        if reject:
            trust *= 0.5
            s["reject"] += 1
            continue
        if track:
            history = (e, G, y, b, z, h[:, 4])
        c = trial
        a = new
        m = None
        if k == 0:
            first = not hit and after == 0
        if hit or after > 0:
            s["witness_skip"] += 1
    if m is None:
        m = verify(c)
    ms = elapsed(start)
    why = reason(m) if ms <= limit else "timeout"
    rec = dict(
        key=key,
        ms=ms,
        free_ms=ms - s["oracle_ms"],
        success=int(why == "ok"),
        reason=why,
        first=int(why == "ok" and first and s["outer"] == 1),
        conflict=int(conflict),
        initial=initial_count,
        queries=s["sdf"] + s["extra"] + s["check_calls"],
        active=len(scale),
        **m
    )
    for (
        col
    ) in "oracle_ms feature_ms net_ms dual_ms minco_ms events_ms match_ms decision_ms verify_ms jac_ms network chosen fallback extract outer inner checks segments retest transfer same hits probes witness_skip contacts matched confidence new stalls reject osc".split():
        rec[col] = s[col]
    for col in ["kkt", "gap"]:
        rec[col] = s[col] / max(1, s["outer"])
    return rec, c, trace


def verified(scene, **options):
    """Offline interface. Failed trial coefficients stay in the research harness."""
    report, c, _ = run6(scene, **options)
    if not report["success"] or not np.isfinite(c).all():
        return None
    audit = evaluate5(scene, c, Counter())
    return c if reason(audit) == "ok" else None
