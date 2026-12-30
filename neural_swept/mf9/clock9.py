from online9 import *


def counterfactual(job):
    sp, k = job
    sc, m = scene(sp, k, 4075000)
    s = Counter()
    tic = now()
    st = begin(sc, s)
    a, b = pick(st, 7, s, 801)
    hist = [st]
    rows = []
    prefix = elapsed(tic)
    for h in (2, 4, 6):
        t = now()
        w = follow(hist, -1 if h == 2 else 0, a, s, 2)
        prefix += elapsed(t)
        if w == "ok" or not len(hist[-1].a):
            break
        for action in np.random.default_rng(m["seed"] + h).permutation(6):
            path = hist.copy()
            ss = Counter()
            start = now()
            reason0 = follow(path, action, b, ss, 8 - h)
            ms = elapsed(start)
            if reason0 == "ok":
                replay(sc, path[-1])
            rows.append(
                dict(
                    split=sp,
                    k=k,
                    h=h,
                    action=action,
                    success=int(reason0 == "ok"),
                    prefix=prefix,
                    ms=ms,
                    total=prefix + ms,
                    queries=queries(ss),
                    steps=len(path) - len(hist),
                    why=reason0,
                )
            )
    return rows


if __name__ == "__main__":
    weights8(801)
    jobs = list(
        it.product(
            ["ID", "hard", "Density", "Combined", "Topology", "Conflict", "Length"],
            range(80),
        )
    )
    rows = [x for y in runbatch("clock9", jobs, counterfactual) for x in y]
    write("clock9", rows)
    result = []
    for h, cap in it.product([2, 4, 6], [5, 10, 15, 20, 35, 50, 100, 1e6]):
        groups = defaultdict(list)
        for x in rows:
            if x["h"] == h:
                groups[x["split"], x["k"]].append(x)

        def good(x):
            return x["success"] and x["total"] <= cap

        fastest = [
            min([x["ms"] for x in z if good(x)], default=np.inf)
            for z in groups.values()
        ]
        cont = [x for z in groups.values() for x in z if x["action"] == 0]
        result.append(
            dict(
                h=h,
                cap=cap,
                n=len(groups),
                oracle=sum(np.isfinite(fastest)),
                continued=sum(good(x) for x in cont),
                common_saved_ms=sum(
                    x["ms"] - y for x, y in zip(cont, fastest) if good(x)
                )
                / max(1, sum(good(x) for x in cont)),
                enumerate_ms=sum(x["ms"] for z in groups.values() for x in z),
            )
        )
    write("clock_summary", result)
