from online8 import *
import online8, base8
from collections import defaultdict
from plan4 import spans
from scipy.optimize import linprog

O = Path(os.getenv("MF9_OUT", "results/mf9"))
M = Path(os.getenv("MF9_MODEL", "models/mf9"))
for p in (O, M):
    p.mkdir(parents=True, exist_ok=True)
base8.O = O
K = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
counts = dict(
    ID=1000,
    hard=1000,
    Shape=500,
    Length=500,
    Topology=500,
    Density=500,
    Conflict=500,
    Combined=1000,
    Scale=300,
    Polygon=300,
)


def scene(sp, k, offset):
    try:
        return scene8(sp, k + offset)[:2]
    except ValueError:
        if sp not in ("Scale", "Polygon"):
            raise
        name = f"{sp}{k+offset}"
        p, c = SHAPES[name]
        SHAPES[name] = (p, c.copy())
        SHAPES[name][1][:, :2] += np.random.default_rng(k + offset).normal(
            0, 1e-9, (8, 2)
        )
        partition(name)
        sc, m, _ = scene8(sp, k + offset)
        m["anchor_jitter"] = 1
        return sc, m


def pick(st, sel, s, seed):
    if not vio(st.a):
        return 0, 8
    if sel == 22:
        from native9 import native_pick

        return native_pick(st, s, seed)
    if 10 <= sel < 22:
        return sel - 10, 8 if sel != 18 else 1
    if sel in [6, 7, 8]:
        a = plan(st, "B7" if sel != 7 else "M8", s, seed, 35)
        if sel == 8:
            t = now()
            score = numpy_score(legacy, *compact(st))
            a = [k for k in np.argsort(-score) if k in fixed8["grid"]["5"]]
            s["features"] += elapsed(t)
        return tuple(map(int, a[:2]))
    a = [0, 1, 8, 10, fixed8["grid"]["1"][0], rule(st), 0, 0, 0, 0][sel]
    if sel == 9:
        a = int(
            np.random.default_rng(int(abs(st.sc[1]).sum() * 1e6) % 2**32).integers(12)
        )
    return a, 8 if a != 8 else 1


def queries(s):
    return s["sdf"] + s["extra"] + s["calls"]


def block(st, expand=False):
    t = st.sc[2]
    w = windows(st.a, t, 1)
    if expand:
        w = spans(w + [[max(0, a - 2), min(len(t), b + 2)] for a, b in st.l.ranges])
    return State(st.sc, st.c, st.a, Lift(t, w))


def update(st, k, s, trust=1.0, inner=20):
    if k != -1 or (trust == 1 and inner == 20):
        d, l = st.move(k, s)
    else:
        tic = now()
        g, b, r, scale = st.lin
        r = r * trust
        z = minimize(
            obj,
            np.zeros_like(r),
            args=(g, b, np.eye(len(r)), np.zeros_like(r)),
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(-r, r)),
            options=dict(maxiter=inner),
        ).x
        l = st.l
        d = l.add(st.c, (z / scale).reshape(-1, 3))
        s["generate"] += elapsed(tic)
    return advance(st, d, l, s)


def progress(hist):
    st, z = hist[-2:]
    g, b, r, scale = z.lin
    v0 = vio(hist[0].a)
    v = vio(z.a)
    old = vio(st.a)
    drop = old**2 - v**2
    pred = old**2 - np.sum(np.maximum(0, 0.09 - descriptor(st, z.c)[1]) ** 2)
    diff = (z.c - st.c)[:, 0] * [1, 1, z.R]
    prev = (
        (st.c - hist[-3].c)[:, 0] * [1, 1, z.R]
        if len(hist) > 2
        else np.zeros_like(diff)
    )
    den = np.linalg.norm(diff) * np.linalg.norm(prev)
    cap = abs(g) @ r
    deficit = (b - cap).clip(0)
    left = danger(st.a)
    right = danger(z.a)
    delta = diff[z.l.ids].ravel()
    last = np.array([vio(s.a) for s in hist[-4:]])
    gains = -np.diff(last)
    return dict(
        v=v,
        v2=v * v,
        v0=v0,
        peak=max(0, 0.09 - z.a[:, 8].min(initial=0.09)),
        actual=drop,
        pred=pred,
        rho=drop / pred if pred > 1e-10 else 0,
        valid=int(pred > 1e-10),
        rel=(old - v) / max(old, 1e-8),
        ratio=v / max(v0, 1e-8),
        mean2=gains[-2:].mean(),
        mean3=gains.mean(),
        trend=gains[-1] - gains[0],
        added=len(right - left),
        gone=len(left - right),
        cos=np.sum(diff * prev) / den if den > 1e-12 else 0,
        direction=int(den > 1e-12),
        sat=np.mean(abs(delta) >= r * 0.999),
        deficit=deficit.max(initial=0),
        limited=np.mean(deficit > 0) if len(b) else 0,
        dof=len(r),
        contacts=len(z.a),
        n=len(z.c),
        radius=z.R,
        conflict=int(conflict(z.a)),
        step=len(hist) - 1,
    )


def follow(
    hist, action, alt, s, steps, deadline=np.inf, limit=np.inf, inner=20, gate_mode=5
):
    # The caller supplies a private list. Record changes of origin explicitly.
    cur = hist[-1]
    first = -1
    trust = 1
    if action >= 6:
        return "replan" if action == 7 else "terminate"
    if action in (1, 2):
        cur = block(cur, action == 2)
    if action == 3:
        cur = hist[0]
        first = alt
    if action == 4:
        cur = block(min(hist, key=lambda a: vio(a.a)))
        first = alt
    if action == 5:
        p = progress(hist)
        trust = 1.2 if p["valid"] and p["rho"] > 0.75 else 0.5
    if action < 0:
        first = alt
    gate = Gate(cur, s, gate_mode)
    for j in range(steps + 1):
        if now() > deadline:
            return "timeout"
        if queries(s) > limit:
            return "query"
        if not vio(cur.a) or j == steps:
            reason0 = verify(cur, gate, s)
            if reason0 == "ok" or j == steps or not len(cur.a):
                return reason0
        if now() > deadline:
            return "timeout"
        cur = update(cur, first if j == 0 else -1, s, trust, inner)
        hist.append(cur)


def replay(sc, z):
    a = evaluate5(sc, z.c, Counter())
    assert reason(a) == "ok", a
    return a


def curve(job):
    sp, k, offset = job
    sc, m = scene(sp, k, offset)
    rows = []
    trace = []
    for sel in np.random.default_rng(m["seed"]).permutation(10):
        s = Counter()
        t = now()
        st = begin(sc, s)
        a, _ = pick(st, sel, s, 801)
        gate = Gate(st, s, 5)
        hist = [st]
        why = "pending"
        cost = elapsed(t)
        for h in range(17):
            tic = now()
            if h:
                st = update(st, a if h == 1 else -1, s)
                hist.append(st)
            if not vio(st.a) or h == 16:
                why = verify(st, gate, s)
            cost += elapsed(tic)
            if why == "ok":
                replay(sc, st)
            if h:
                p = progress(hist)
                info = dict(
                    **(m | p),
                    selector=sel,
                    a=a,
                    h=h,
                    ms=cost,
                    queries=queries(s),
                    contacts_id=str(sorted(danger(st.a))),
                    window=str(st.l.ranges),
                    event_min=st.a[:, 8].min(initial=1e6),
                    trust=st.lin[2].max(),
                    passed=int(why == "ok"),
                )
                if k < 3:
                    v = gate5(sc[0], st.c, *sc[2:])
                    info.update(upper=v[:, 0].min(), lower=v[:, 1].min())
                trace.append(info)
            if h in K or why == "ok" or not len(st.a):
                for budget in K:
                    if budget == h or (budget > h and (why == "ok" or not len(st.a))):
                        rows.append(
                            dict(
                                **m,
                                selector=sel,
                                a=a,
                                K=budget,
                                used=h,
                                ms=cost,
                                queries=queries(s),
                                success=int(why == "ok"),
                            )
                        )
            if why == "ok" or not len(st.a):
                break
    return rows, trace


def summarize(rows):
    result = []
    for sp in ["ALL"] + sorted(set(r["split"] for r in rows)):
        for a in range(10):
            d = [r for r in rows if r["selector"] == a and sp in ("ALL", r["split"])]
            for k in K:
                q = [r for r in d if r["K"] == k]
                result.append(
                    dict(
                        split=sp,
                        selector=a,
                        K=k,
                        n=len(q),
                        hits=sum(r["success"] for r in q),
                        ms=np.mean([r["ms"] for r in q]),
                        queries=np.mean([r["queries"] for r in q]),
                    )
                )
    write("success_iteration_curve", result)
    write(
        "time_success_pareto",
        [
            r
            for r in result
            if not any(
                x["split"] == r["split"]
                and x["hits"] >= r["hits"]
                and x["ms"] < r["ms"]
                for x in result
            )
        ],
    )


if __name__ == "__main__":
    for seed in seeds:
        weights8(seed)
    size = int(sys.argv[1])
    jobs = [(sp, k, 70000) for sp in counts for k in range(size)]
    out = runbatch("curve", jobs, curve)
    rows = [r for v, _ in out for r in v]
    assert len(rows) == 100 * len(jobs)
    write("first_action_iterations", rows)
    write("progress", [r for _, v in out for r in v])
    summarize(rows)
