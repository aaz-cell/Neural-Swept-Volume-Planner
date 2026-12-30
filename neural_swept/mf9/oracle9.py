from core9 import *


def feature(hist, a, ms, cap, budget):
    p = progress(hist)
    z = hist[-1]
    x = encode(*compact(z)) if len(z.a) else np.zeros(61)
    return np.r_[
        list(p.values()), x, np.eye(12)[a], ms, ms / p["step"], max(0, cap - ms), budget
    ]


def oracle(job):
    sp, k, offset = job
    sc, m = scene(sp, k, offset)
    t = now()
    s = Counter()
    st = begin(sc, s)
    a, b = pick(st, 7, s, 801)
    hist = [st]
    rows = []
    saved = []
    used = elapsed(t)
    for h in [2, 4, 6, 8]:
        start = now()
        why = follow(hist, -1 if h == 2 else 0, a, s, 2)
        used += elapsed(start)
        if why == "ok":
            replay(sc, hist[-1])
            break
        if not len(hist[-1].a) or len(hist) != h + 1:
            break
        p = progress(hist)
        state = hist[-1]
        saved.append((h, state.c, state.a, state.l.ranges))
        x = feature(hist, a, used, 35, 4)
        for d in range(6):
            branch = hist.copy()
            ss = Counter()
            tic = now()
            w = follow(branch, d, b, ss, 8)
            cost = elapsed(tic)
            end = branch[-1]
            audit0 = evaluate5(sc, end.c, Counter())
            if w == "ok":
                assert reason(audit0) == "ok"
            row = dict(
                split=sp,
                id=k,
                seed=m["seed"],
                first=a,
                alt=b,
                h=h,
                window=str(state.l.ranges),
                elapsed=used,
                action=d,
                ms=cost,
                steps=len(branch) - len(hist),
                success=int(w == "ok"),
                clearance=audit0["clearance"],
                jerk=audit0["jerk"],
                reason=w,
                remaining=vio(end.a),
                new=len(danger(end.a) - danger(state.a)),
                queries=queries(ss),
                **p
            )
            rows.append((row, x))
    return rows, saved


def generate(tag, jobs):
    out = runbatch(tag, jobs, oracle)
    data = [r for rows, _ in out for r in rows]
    write(tag, [r for r, x in data])
    X = np.stack([x for r, x in data[::6]])
    Y = np.array(
        [
            [r[k] for k in ("success", "steps", "ms", "remaining", "new")]
            for r, x in data
        ]
    ).reshape(-1, 6, 5)
    np.savez(O / (tag + ".npz"), X=X, Y=Y)
    for h in [2, 4, 6, 8]:
        idx = [r["h"] == h for r, x in data[::6]]
        for rem in [1, 2, 4, 8]:
            y = (Y[idx, :, 0] > 0) & (Y[idx, :, 1] <= rem)
            print(
                tag,
                h,
                rem,
                len(y),
                y.sum(0),
                y.any(1).sum(),
                (y & (y.sum(1) == 1)[:, None]).sum(0),
                flush=True,
            )


if __name__ == "__main__":
    tag = sys.argv[1]
    offset = {"pilot": 71000, "train9": 72000, "val9": 2074000, "hold9": 4075000}[tag]
    jobs = list(
        it.product(
            ["ID", "hard", "Density", "Combined", "Topology", "Conflict", "Length"],
            range(int(sys.argv[2])),
            [offset],
        )
    )
    weights8(801)
    generate(tag, jobs)
