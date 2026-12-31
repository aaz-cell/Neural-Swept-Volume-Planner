"""Summarize residual information without changing the solved trajectories."""

from synthetic11 import *


def inspect(g, sc, key_, data, method):
    trace = []
    row, c = repair(g, sc, cfg(method, cap=np.inf), trace)
    name, q, t, o = sc

    def pack(x):
        a = x["h"]
        p = a[a[:, DIST] < SAFE]
        if not len(p):
            return {}
        nums = np.unique(p[:, ENTITY])
        grad = adjoint(p, control(t), s.radius)
        u = grad / np.linalg.norm(grad, axis=1, keepdims=True).clip(1e-9)
        return dict(
            count=len(p),
            norm=float(np.linalg.norm(SAFE - p[:, DIST])),
            overlap=int((p[:, 0] < 0).sum()),
            conflicts=int((u @ u.T < -0.6).sum() // 2),
            ids=len(nums),
            max_conflict=max(0.0, -(u @ u.T).min()),
        )

    s = Solid(partition(name)[0], g, None if g is not None else o)
    base = dict(
        uid=key_,
        dataset=data,
        name=name,
        steps=row["steps"],
        reason=row["reason"],
        n=len(t),
    )
    if trace:
        pre, last = trace[0], trace[-1]
        md = metrics(last["c"], t)
        base.update(
            init=pre["d"],
            end=last["d"],
            best=max(x["d"] for x in trace),
            minpred=pre.get("pred"),
            pred=trace[-2].get("pred") if len(trace) > 1 else None,
            dyn=md["dynamic"],
        )
        for pfx, x in [("first", pre), ("last", last)]:
            base.update({pfx + "_" + k: v for k, v in pack(x).items()})
    return base


def collect(method):
    rows = []
    for i in range(240):
        sc, m = synth("dev", i)
        rows.append(inspect(None, sc, "dev." + str(i), m["split"], method))
    devs = {
        r["uid"]
        for r in read(OUT / "frozen.csv")
        if r["dev"] == "1" and r["front"] == "repair"
    }
    for job in old.spec():
        if job[0] == "barn" and job[1] % 5 != 2:
            continue
        grid, l = load(job)
        for m, sc in l:
            if key(m) in devs:
                rows.append(inspect(grid, sc, key(m), m["dataset"], method))
    write(OUT / ("diagnose_" + method + ".csv"), rows)
    for (d,), a in group(
        [r for r in rows if r["reason"] not in ["endpoint", "ok"]], "dataset"
    ).items():
        print(
            d,
            len(a),
            "init,final,lt 2mm fail,best,conflicts,dynbad",
            *[round(np.mean([r.get(k, 0) for r in a]), 3) for k in ["init", "end"]],
            sum(r["end"] > 0.088 for r in a),
            round(np.mean([r["best"] for r in a]), 3),
            sum(r.get("last_conflicts", 0) > 0 for r in a),
            sum(r.get("dyn", 0) > 1 for r in a),
            flush=True
        )


if __name__ == "__main__":
    collect(sys.argv[1])
