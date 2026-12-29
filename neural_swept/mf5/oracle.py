from repair import *

seeds = "zero grad row norm qp left right cw ccw rand1 rand2 history".split()


def buildbank():
    X = []
    Y = []
    for i in range(100):
        scene, _ = make5("bank", i)
        name, q, t, o = scene
        s = Counter()
        c, a = initial(scene, s)
        lift = Lift(t, windows(a, t, 1))
        m, z, x, tr = project(scene, c, a, lift, s)
        if reason(m) == "ok" and len(a) and a[:, 8].min() < 0.09:
            G, b, *_ = linear(a, lift, t, 1, s)
            x[:, :2] = (rot(-q[lift.ids, 2]) @ x[:, :2, None])[:, :, 0]
            X.append([b.max(), len(b) / 10, len(x) / 10])
            Y.append(
                np.stack(
                    [
                        np.interp(np.linspace(0, 1, 16), np.linspace(0, 1, len(v)), v)
                        for v in x.T
                    ],
                    1,
                )
            )
    np.savez(O / "bank.npz", x=X, y=Y)


def baseline5(scene, k):
    tic = clock()
    if k in ("Safe", "FullSafe"):
        r, tr = strict(scene, k)
    elif k in ("Fast", "FullFast"):
        r, tr = refine(scene, k)
    else:
        r, tr = plan4(scene, k)
    z = np.asarray(tr["coeff"])
    s = Counter()
    m = evaluate5(scene, z, s)
    for a in ["iters", "evals", "verify_ms", "screen_ms", "search_ms"]:
        s[a] += r.get(a, 0)
    s["sdf"] = r["queries"]
    return dict(**metrics(m, s, tic), active=r["active"], old_ms=r["ms"]), z


def trial(scene, k):
    if not k.startswith("W"):
        r, z = baseline5(scene, k)
        return r, dict()
    tic = clock()
    s = Counter()
    name, q, t, o = scene
    c, a = initial(scene, s)
    w, seed = k[1:].split("_")
    lift = Lift(t, windows(a, t, int(w)))
    m, z, x, tr = project(scene, c, a, lift, s, seed)
    rec = metrics(m, s, tic)
    return dict(
        **rec, active=x.size, shift=np.linalg.norm(x), blocks=len(lift.blocks)
    ), dict(x=x, ids=lift.ids, ranges=lift.ranges, trace=tr)


def trials(job):
    id, split, i = job
    scene, meta = make5(split, i)
    name, q, t, o = scene
    keys = ["W%d_zero" % w for w in range(10)] + ["W1_" + k for k in seeds[1:]]
    if split == "oracle":
        keys += [
            "Safe",
            "FullSafe",
            "Fast",
            "FullFast",
            "Geo10",
            "E8",
            "E2",
            "Screen",
        ] + ["W%d_%s" % (w, k) for w in (0, 3, 9) for k in ("grad", "qp", "norm")]
    elif split != "train":
        keys = keys[:10] + ["W1_qp", "W1_norm"]
    else:
        keys = keys[:10] + ["W1_qp", "W1_norm", "W1_left", "W1_right"]
    rep = 3 if split == "oracle" else 1
    rng = np.random.default_rng(meta["seed"])
    d = defaultdict(list)
    aux = {}
    for j in range(rep):
        for k in rng.permutation(keys):
            k = str(k)
            r, details = trial(scene, k)
            d[k].append(r)
            aux[k] = details
    rows = []
    for k, v in d.items():
        ms = [r["ms"] for r in v]
        r = v[np.argsort(ms)[len(ms) // 2]]
        rows.append(
            dict(
                id=id,
                key=k,
                name=str(name),
                n=len(t),
                kind=meta["kind"],
                density=meta["density"],
                known=int(meta["reference"] is not None),
                **r
            )
        )
    c, a = initial(scene, Counter())
    return id, dict(
        rows=rows,
        aux=aux,
        times={k: [r["ms"] for r in v] for k, v in d.items()},
        name=name,
        q=q,
        t=t,
        o=o,
        a=a,
        meta=meta,
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    report = []
    for id, rr in groups.items():
        for family, cond in dict(
            Window=lambda k: k.endswith("_zero"),
            Warm=lambda k: k.startswith("W1_"),
            Solver=lambda k: not k.startswith("W")
            or k in ("W1_zero", "W9_zero", "W1_qp"),
            Joint=lambda k: True,
            Fixed=lambda k: k == "W1_zero",
            Safe=lambda k: k == "Safe",
            FullSafe=lambda k: k == "FullSafe",
        ).items():
            pool = [r for r in rr if cond(r["key"])]
            ok = [r for r in pool if r["success"]]
            fastest = min(ok or pool, key=lambda r: r["ms"])
            report.append(
                dict(
                    id=id,
                    family=family,
                    smallest=min(ok, key=lambda r: r["active"])["key"] if ok else "",
                    quality=min(ok, key=lambda r: r["jerk"])["key"] if ok else "",
                    budget35=min(
                        [r for r in ok if r["ms"] <= 35],
                        key=lambda r: r["jerk"],
                        default={"key": ""},
                    )["key"],
                    **{
                        k: fastest[k]
                        for k in [
                            "key",
                            "ms",
                            "success",
                            "queries",
                            "evals",
                            "iters",
                            "clearance",
                            "lower",
                        ]
                    }
                )
            )
    save5("ceilings", report)
    for family in sorted(set(r["family"] for r in report)):
        p = [r for r in report if r["family"] == family]
        v = [r["ms"] for r in p]
        print(
            family,
            len(p),
            sum(r["success"] for r in p),
            np.mean(v),
            np.percentile(v, [95, 99]),
            np.mean([r["evals"] for r in p]),
        )


if __name__ == "__main__":
    if not (O / "bank.npz").exists():
        buildbank()
    for arg in sys.argv[1:]:
        split, n = arg.split(":")
        rows = [
            r for x in batch(split, dataset(split, int(n)), trials) for r in x["rows"]
        ]
        save5(split, rows)
        if split == "oracle":
            summarize(rows)
