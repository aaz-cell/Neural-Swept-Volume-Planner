from branch7 import *


def oracle(job):
    split, i, rep, depth = job
    sc, m, ref = scene7(split, i)
    s = Counter()
    start = now()
    st = begin(sc, s)
    init = elapsed(start)
    X, aux = features7(st)
    m.update(
        initial=st.a[:, 8].min(initial=0.108),
        conflict=int(conflict(st.a)),
        active=len(st.a),
        variables=len(st.l.ids) * 3,
    )
    rows = []
    pool = {}
    records = []
    for k in range(A):
        s = Counter()
        tic = now()
        if len(st.a) and vio(st.a) > 0:
            d, l = st.move(k, s)
        else:
            d, l = st.c, st.l
        sig = (d.round(9).tobytes(), tuple(l.ids))
        alias = pool.setdefault(sig, k)
        if alias != k:
            rows.append(dict(rows[alias], action=k, alias=alias))
            records.append(records[alias])
            continue
        costs = []
        trace = []
        for j in range(rep):
            ss = Counter()
            tt = now()
            end, why, new = rollout(
                st,
                [k],
                Cache(sc, st.c, ss, "coarse"),
                ss,
                trace=trace if not j else None,
            )
            costs.append(elapsed(tt) + init)
        audit = evaluate5(sc, end.c, Counter())
        assert why != "ok" or reason(audit) == "ok"
        row = dict(
            **m,
            action=k,
            alias=k,
            success=int(why == "ok"),
            reason=why,
            ms=np.median(costs),
            new=new,
            violation=max(0, 0.09 - audit["clearance"]),
            lower=audit["lower"],
            clearance=audit["clearance"],
            jerk=audit["jerk"],
            length=audit["length"],
            lateral=audit["lateral"],
            omega=audit["omega"],
            generation=s["generate"],
            after_ms=np.median(costs) - init - s["generate"],
            queries=ss["calls"] + ss["sdf"] + ss["extra"] + s["sdf"],
            state=0
        )
        rows.append(row)
        if trace:
            nxt = trace[0][2]
            records.append((residual(st, d), labels(st, nxt), vio(nxt.a) - vio(st.a)))
        else:
            records.append(None)
    extra = []
    if depth and len(st.a) and vio(st.a) > 0:
        for k in range(A):
            for h in range(A):
                ss = Counter()
                tic = now()
                z, w, _ = rollout(st, [k, h], Cache(sc, st.c, ss, "coarse"), ss)
                ms = elapsed(tic) + init
                if w == "ok":
                    assert reason(evaluate5(sc, z.c, Counter())) == "ok"
                extra.append(dict(**m, k=k, h=h, success=int(w == "ok"), ms=ms))
    return dict(sc=sc, ref=ref, X=X, aux=aux, rows=rows, records=records, extra=extra)


def generate(split, count, rep=3, depth=0):
    a = batch(split, [(split, i, rep, i < depth) for i in range(count)], oracle)
    rows = [r for x in a for r in x["rows"]]
    save(split, rows)
    if depth:
        save(split + "_two", [r for x in a for r in x["extra"]])
    y = np.array([r["success"] for r in rows]).reshape(-1, A)
    print(split, len(a), y.sum(0), y.any(1).sum(), flush=True)


if __name__ == "__main__":
    generate(sys.argv[1], *map(int, sys.argv[2:]))
