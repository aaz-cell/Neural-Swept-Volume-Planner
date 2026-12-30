from value9 import *


def decide(hist, a, key, s, seed, ms, cap, rem):
    tic = now()
    if key in ("Top2", "Retry"):
        return 3
    if key == "M9old":
        x, y = hist[0], hist[-1]
        return (
            8 if 0 < vio(y.a) < 0.65 * vio(x.a) and not danger(y.a) - danger(x.a) else 3
        )
    p = progress(hist)
    s["progress"] += elapsed(tic)
    if key.startswith("R") and key not in ["R8", "R9", "Residual"]:
        return rule9(p, key, rules()[0] if key == "R7" else (0.02, 0.01, -0.3))
    if key == "Trigger" and p["rel"] > 0.1 and not p["added"] and p["cos"] > -0.5:
        return 0
    if key == "Cost" and (cap - ms < 1 or p["ratio"] < 0.15):
        return 6 if cap - ms < 0.3 else 0
    t = now()
    x = feature(hist, a, ms, min(35, cap), rem)
    s["features"] += elapsed(t)
    t = now()
    if key == "R8":
        score = tree(rules()[1], x)
    elif key == "R9":
        models = rules()[2]
        score = models[0] + 0.25 * sum(tree(h, x) for h in models[1:])
    else:
        v = predict(x, seed, int(key == "Aug"))
        s["calls_nn"] += 1
        score = v[:, int(np.log2(min(8, rem)))] - 0.003 * v[:, 4]
        if key == "Steps":
            score -= 0.04 * v[:, 7]
        if key == "Residual":
            score = v[:, 8]
        if key == "Cost":
            score += 0.05 * v[:, 9]
    s["inference"] += elapsed(t)
    return int(np.argmax(score)) if np.isfinite(score).all() else 0


def solve(
    sc,
    sel=7,
    key="Long",
    cap=35,
    seed=801,
    total=8,
    limit=np.inf,
    inner=20,
    record=None,
    mode=5,
):
    tic = now()
    deadline = tic + 0.001 * cap
    s = Counter()
    st = begin(sc, s)
    a, b = pick(st, sel, s, seed)
    hist = [st]
    points = {
        "Twice": [2, 4],
        "Every": list(range(1, total)),
        "Trigger": [2, 4, 6],
        "Cost": [2, 4, 6],
        "Quarter": list(range(4, total, 4)),
    }.get(key, [] if key == "Long" else [4])
    ends = [h for h in points if h < total] + [total]
    d = -1
    actions = []
    restarts = 0
    for target in ends:
        if d == 8:
            hist[-1] = block(hist[-1])
            d = -1
            act = b
        else:
            act = a if d == -1 else b
        w = follow(
            hist, d, act, s, target - len(hist) + 1, deadline, limit, inner, mode
        )
        if record is not None:
            record.append((d, w, hist.copy()))
        if (
            w in ["ok", "timeout", "query", "terminate", "replan"]
            or target == total
            or not len(hist[-1].a)
            or len(hist) < 2
        ):
            break
        t = now()
        d = decide(hist, a, key, s, seed, elapsed(tic), cap, total - len(hist) + 1)
        if d in [3, 4]:
            if restarts:
                d = 0
            else:
                restarts += 1
        s["decision"] += elapsed(t)
        actions.append(str(d))
    ms = elapsed(tic)
    if ms > cap:
        w = "timeout"
    if queries(s) > limit:
        w = "query"
    row = dict(
        sel=sel,
        key=key,
        model=seed,
        total=total,
        cap=cap,
        action=a,
        decisions="/".join(actions),
        success=int(w == "ok"),
        reason=w,
        ms=ms,
        over=max(0, ms - cap),
        steps=len(hist) - 1,
        queries=queries(s),
        **{
            k: s[k]
            for k in "features inference progress calls_nn events decision generate verify".split()
        }
    )
    end = hist[-1]
    audit(sc, row, end.c)
    t = sc[2]
    v = basis(t[:, None] * np.linspace(0, 1, 17), 1) @ end.c
    acc = basis(t[:, None] * np.linspace(0, 1, 17), 2) @ end.c
    speed = np.linalg.norm(v[:, :, :2], axis=2)
    row["curvature"] = np.max(
        abs(v[:, :, 0] * acc[:, :, 1] - v[:, :, 1] * acc[:, :, 0])
        / np.maximum(0.08, speed) ** 3
    )
    return row, end.c if row["success"] else None


primary = [(a, "Long") for a in [0, 1, 2, 6, 7]] + [
    (6, "Top2"),
    (7, "Retry"),
    (7, "M9old"),
    (7, "R7"),
    (7, "Value"),
    (7, "Trigger"),
]


def tasks(tag):
    if tag == "cross":
        return list(it.product([0, 1, 2, 4, 7], ["Long", "R6", "R7", "Value"]))
    if tag == "ablate":
        return [
            (7, k)
            for k in [
                "Long",
                "M9old",
                "R2",
                "R3",
                "R4",
                "R5",
                "R6",
                "R7",
                "R8",
                "R9",
                "Steps",
                "Residual",
                "Value",
                "Twice",
                "Quarter",
                "Every",
                "Trigger",
                "Cost",
                "Aug",
            ]
        ]
    return primary if tag != "seeds9" else [(7, "Long"), (7, "Value"), (7, "Trigger")]


def bench(job):
    sp, k, tag, offset = job
    sc, m = scene(sp, k, offset)
    group = list(
        it.product(
            tasks(tag),
            (
                [5, 10, 15, 20, 35, 50, 100]
                if tag == "budget"
                else [1e6 if tag in ("cross", "ablate", "query") else 35]
            ),
            seeds if tag == "seeds9" else [801],
        )
    )
    np.random.default_rng(m["seed"]).shuffle(group)
    out = []
    if tag in ["main", "history", "budget", "smoke"]:
        group.append(((0, "Long"), 35, 801))
    for i, ((sel, key), cap, seed) in enumerate(group):
        total = (
            4
            if i == len(group) - 1 and tag in ["main", "history", "budget", "smoke"]
            else 8
        )
        r, _ = solve(sc, sel, key, cap, seed, total, 2000 if tag == "query" else np.inf)
        out.append(dict(**m, **r))
    return out


if __name__ == "__main__":
    tag = sys.argv[1]
    n = int(sys.argv[2])
    for seed in seeds:
        params(seed)
        weights8(seed)
    rules()
    import os

    if tag == "serial":
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for k in range(3):
            bench(("ID", k, "serial", 16000000))
    offset = dict(history=0, smoke=78000, serial=14000000).get(tag, 10000000)
    jobs = [
        (sp, k, tag, offset)
        for sp, v in (sizes if tag == "history" else counts).items()
        if sp != "Repeat"
        for k in range(min(n, v))
    ]
    np.random.default_rng(9001).shuffle(jobs)
    out = runbatch(tag, jobs, bench) if tag != "serial" else [bench(j) for j in jobs]
    rows = [r for a in out for r in a]
    write(tag, rows)
    print(tag, len(rows), sum(r["wrong"] for r in rows))
