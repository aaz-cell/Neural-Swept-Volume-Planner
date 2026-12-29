from gate7 import *
from res7 import *


def setup7(seeds):
    global models
    models = {seed: (load(seed), getR(seed)) for seed in seeds}


def rule(st):
    g, b, r, _ = st.lin
    return (
        8 if conflict(st.a) or np.any(abs(g) @ r < b) or st.a[:, 8].min() < -0.09 else 1
    )


@torch.no_grad()
def rank(st, key, s, nets, remaining, rng):
    if key in ("M0", "M1"):
        return [0]
    if key == "M2":
        return rng.permutation(A)
    if key == "M3":
        return [rule(st)]
    if key.startswith("F"):
        return [int(key[1:])]
    if key == "Rule2":
        return [0, 8, 1]
    if key == "Rule3":
        return [8, 1, 3, 0]
    if key == "M9":
        imp, add, gone, err = st.hist
        if not (
            conflict(st.a)
            or add
            or err > 0.05
            or (st.hist != (0, 0, 0, 0) and imp < 0.005)
            or rule(st) == 8
        ):
            return [0]
    t = now()
    X, h = features7(st, min(35, remaining))
    s["features"] += elapsed(t)
    mapping = dict(
        M5="N2",
        M6="N4",
        M7="N5",
        M9="Aug",
        M10="N4",
        M11="N4",
        M12="N4",
        M13="N4",
        Top3="N4",
        Every="Aug",
    )
    k = mapping.get(key, key)
    nn, res = nets
    score = np.zeros(A)
    if key not in ("M4", "M8", "Probe"):
        t = now()
        score = score7(nn, k, X, h).copy()
        s["inference"] += elapsed(t)
        s["net"] += 1
    if key in ("M4", "M8", "M11", "Probe"):
        arrays = []
        for j in range(A):
            d, _ = st.move(j, s)
            if key == "Probe":
                score[j] = -np.linalg.norm((0.09 - fixed(st.sc, d, st.a)).clip(0))
                s["extra"] += len(X)
            else:
                arr = residual(st, d)
                if key == "M4":
                    score[j] = -np.linalg.norm((0.09 - arr[:, 4]).clip(0))
                else:
                    arrays.append(np.c_[X, arr])
        if arrays:
            t = now()
            v = res(torch.Tensor(np.stack(arrays))).numpy()
            score -= (
                np.linalg.norm(
                    (0.09 - np.stack(arrays)[:, :, 29] - 0.1 * v[:, :, 1]).clip(0),
                    axis=1,
                )
                + 0.04 * v[:, :, 3].max(1).clip(0)
                + 0.1 * v[:, :, 4].mean(1)
            )
            s["inference"] += elapsed(t)
            s["net"] += 1
    if not np.isfinite(score).all():
        return [0]
    return np.argsort(-score)


def iterative(st, key, s, nets, deadline, rng, gate, trace, steps):
    hist = []
    tried = set()
    first = -1
    stale = 0
    prev = None
    for j in range(steps + 1):
        if now() > deadline:
            return st, "timeout", first
        if not len(st.a) or vio(st.a) == 0 or j == steps:
            w = verify(st, gate, s)
            if w == "ok" or j == steps or not len(st.a):
                return st, w, first
        candidates = rank(st, key, s, nets, (deadline - now()) * 1000, rng)
        k = next((u for u in candidates if u not in tried), -1)
        if j == 0:
            first = k
        d, l = st.move(k, s)
        nxt = advance(st, d, l, s, True)
        inc = nxt.hist[0]
        if inc < -0.15 * vio(st.a) - 1e-5:
            tried.add(k)
            s["rollback"] += 1
            continue
        if trace is not None:
            trace.append((st, k, nxt))
        tried.clear()
        st = nxt


def run(sc, key, seed=701, cap=1e6, steps=4, trace=None, mode=None):
    tic = now()
    deadline = tic + 0.001 * cap
    s = Counter()
    st = begin(sc, s)
    rng = np.random.default_rng(int(np.abs(sc[1]).sum() * 1e6) % 2**32)
    if mode is None:
        mode = (
            1
            if key == "M0"
            else 7 if key in ["M12", "M13", "Top3", "Rule2", "Rule3"] else 5
        )
    gate = Gate(st, s, mode)
    nets = models[seed]
    if not vio(st.a):
        end = st
        w = verify(st, gate, s)
        first = -1
    elif key in ("Every", "M9"):
        end, w, first = iterative(st, key, s, nets, deadline, rng, gate, trace, steps)
    else:
        order = rank(st, key, s, nets, cap, rng)
        first = int(order[0])
        seen = set()
        width = {"M12": 2, "M13": 2, "Top3": 3, "Rule2": 2, "Rule3": 3}.get(key, 1)
        if key == "M13":
            # Keep two independently evolved prefixes, compare raw nonlinear outcomes.
            branches = []
            for j in order:
                d, l = st.move(j, s)
                sig = d.round(9).tobytes()
                if sig in seen:
                    continue
                seen.add(sig)
                b = advance(st, d, l, s, True)
                branches.append((vio(b.a), j, b))
                if len(branches) == 2 or now() > deadline:
                    break
            for _, j, b in sorted(branches, key=lambda x: x[0]):
                s["tries"] += 1
                if trace is not None:
                    trace.append((st, j, b))
                end, w, _ = rollout(b, [], gate, s, steps - 1, deadline, trace)
                if w == "ok" or now() > deadline:
                    break
        else:
            for j in order:
                if width > 1:
                    d, l = st.move(j, s)
                    sig = d.round(9).tobytes()
                    if sig in seen:
                        continue
                    seen.add(sig)
                s["tries"] += 1
                end, w, _ = rollout(st, [j], gate, s, steps, deadline, trace)
                if w == "ok" or now() > deadline or s["tries"] >= width:
                    break
    ms = elapsed(tic)
    if ms > cap:
        w = "timeout"
    r = dict(
        method=key,
        model_seed=seed,
        budget=cap,
        steps=steps,
        gate=mode,
        first=first,
        ms=ms,
        queries=s["sdf"] + s["extra"] + s["calls"],
        success=int(w == "ok"),
        reason=w,
        initial=st.a[:, 8].min(initial=0.108),
        conflict=int(conflict(st.a)),
        nrows=len(st.a),
    )
    for (
        k
    ) in "net features inference events verify generate extra eval checks early pending reuse depth tries rollback iters".split():
        r[k] = s[k]
    return r, end.c


def audit(sc, r, c):
    tic = now()
    m = evaluate5(sc, c, Counter())
    r.update(**m, audit_ms=elapsed(tic), wrong=int(r["success"] and reason(m) != "ok"))
    assert not r["wrong"]


def solve(sc, key="M10", seed=701, budget=35):
    if seed not in globals().get("models", {}):
        setup7([seed])
    n, q, t, o = sc
    if not (
        n in names
        and q.shape == (len(t) + 1, 3)
        and len(t) >= 2
        and t.ndim == 1
        and len(o) > 0
        and o.shape == (len(o), 2)
        and all(np.isfinite(v).all() for v in (q, t, o))
        and (t > 0).all()
        and np.isfinite(budget)
        and budget > 0
    ):
        raise ValueError("invalid scene or deadline")
    sc = (n, *(np.ascontiguousarray(v, dtype=float) for v in (q, t, o)))
    r, c = run(sc, key, seed, budget)
    audit(sc, r, c)
    return r, c if r["success"] else None


def task(job):
    tag, sp, i = job
    sc, m, _ = scene7(sp, i)
    ks = ["M" + str(j) for j in range(14)] + [
        "F8",
        "F1",
        "F12",
        "Every",
        "Rule2",
        "Top3",
        "Probe",
        "N3",
        "N6",
        "N7",
    ]
    limits = [1e6]
    seeds = [701]
    if tag == "budgets":
        limits = [20, 35, 50, 100]
        ks = ks[:15]
    if tag == "seeds":
        seeds = [701, 702, 703]
        ks = ["M6", "M7", "M9", "M10", "M12"]
    if tag == "strong":
        ks = [
            "M0",
            "M1",
            "F8",
            "M6fixed",
            "M10",
            "M12",
            "Rule2",
            "Rule3",
            "Top3",
            "Aug",
            "M9",
            "Every",
        ]
    if tag == "fair":
        ks = ["F0", "F1", "F8", "F12", "M3", "M6", "M7", "M10", "M2", "M4", "M8", "M11"]
    if tag == "confirm":
        ks = ["M0", "M1", "F8", "M3", "M6", "M10", "M12", "Rule2", "M13", "Top3"]
    if tag == "ood":
        ks = ks[:15] + ["Rule2"]
    cases = [(k, b, seed) for k in ks for b in limits for seed in seeds]
    np.random.default_rng(m["seed"]).shuffle(cases)
    rows = []
    for k, b, seed in cases:
        r, c = run(
            sc,
            "M6" if k == "M6fixed" else k,
            seed,
            b,
            mode=5 if tag == "fair" else 1 if k == "M6fixed" else None,
        )
        r["method"] = k
        audit(sc, r, c)
        rows.append(dict(r, **m))
    return rows


if __name__ == "__main__":
    tag = sys.argv[1]
    setup7([701, 702, 703] if tag == "seeds" else [701])
    jobs = [
        (tag, sp, i)
        for arg in sys.argv[2:]
        for sp, n in [arg.split(":")]
        for i in range(int(n))
    ]
    np.random.default_rng(77).shuffle(jobs)
    save(tag, [r for a in batch(tag, jobs, task) for r in a])
