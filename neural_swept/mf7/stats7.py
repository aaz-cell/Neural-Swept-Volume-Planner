from value7 import *
from scipy.stats import binomtest


def group(rows, cols):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in cols.split())].append(r)
    return d


def col(a, k):
    return np.array([float(x[k]) for x in a])


def means(a, fields):
    return {k: np.mean(col(a, k)) for k in fields.split()}


def offline():
    results = []
    actions = []
    ov = []
    oracle = []
    nets = load()
    for sp in ["pilot", "pilot2", "ID", "hard", "train", "val"]:
        a = read(sp)
        Y = col(a, "success").reshape(-1, A)
        t = col(a, "ms").reshape(-1, A)
        aliases = col(a, "alias").reshape(-1, A) == np.arange(A)
        u = Y.any(1)
        union = Y.sum(1)
        for j in range(A):
            rows = a[j::A]
            real = [x for x in rows if x["action"] == x["alias"]]
            actions.append(
                dict(
                    split=sp,
                    action=j,
                    ok=int(Y[:, j].sum()),
                    unique=int(((Y[:, j] > 0) & (union == 1)).sum()),
                    distinct=int(aliases[:, j].sum()),
                    **(
                        means(real, "generation after_ms ms lateral omega queries")
                        if real
                        else {}
                    )
                )
            )
            for k in range(A):
                ov.append(dict(split=sp, i=j, j=k, both=int(Y[:, j] @ Y[:, k])))
        two = 0
        if sp.startswith("pilot"):
            g = group(read(sp + "_two"), "seed")
            two = sum(max(col(h, "success")) for h in g.values())
        oracle.append(
            dict(
                split=sp,
                n=len(Y),
                greedy=Y[:, 0].sum(),
                best=Y.sum(0).max(),
                coverage=u.sum(),
                extra=u.sum() - Y[:, 0].sum(),
                two=two,
                free=np.where(u, np.where(Y, t, np.inf).min(1), t[:, 0]).mean(),
                enum=(t * aliases).sum(1).mean(),
                **{
                    "by" + str(b): np.any((Y > 0) & (t <= b), 1).sum()
                    for b in [20, 35, 50, 100]
                }
            )
        )
        if sp not in ["ID", "hard"]:
            continue
        for x in samples(sp):
            a = x["rows"]
            i = a[0]["id"]
            for key in ["N2", "N3", "N4", "N5", "N6", "N7", "Aug"]:
                scores = score7(nets, key, x["X"], x["aux"])
                rank = []
                for j in np.argsort(-scores):
                    v = a[j]["alias"]
                    if v not in rank:
                        rank.append(v)
                for j in range(A):
                    results.append(
                        dict(
                            split=sp,
                            id=i,
                            key=key,
                            action=j,
                            rank=rank.index(a[j]["alias"]),
                            score=scores[j],
                            ok=a[j]["success"],
                            ms=a[j]["ms"],
                            **{
                                "top" + str(w): max(a[h]["success"] for h in rank[:w])
                                for w in [1, 2, 3]
                            }
                        )
                    )
    for k, a in [
        ("actions", actions),
        ("overlap", ov),
        ("oracle", oracle),
        ("scores", results),
    ]:
        save(k, a)


def stats():
    summary = []
    paired = []
    deltas = []
    strata = []
    outcomes = []
    rng = np.random.default_rng(723)
    for tag in [
        "main",
        "fair",
        "seeds",
        "strong",
        "budgets",
        "confirm",
        "ood",
        "fast",
        "blind",
    ]:
        if not (OUT / (tag + ".csv")).exists():
            continue
        for (sp, model, limit), rows in group(
            read(tag), "split model_seed budget"
        ).items():
            label = dict(tag=tag, split=sp, model=model, limit=limit)
            methods = {
                k[0]: sorted(v, key=lambda x: int(x["id"]))
                for k, v in group(rows, "method").items()
            }
            for key, a in methods.items():
                t = col(a, "ms")
                s = col(a, "success")
                assert not col(a, "wrong").any()
                summary.append(
                    dict(
                        **label,
                        key=key,
                        count=len(a),
                        ok=s.sum(),
                        **means(
                            a,
                            "ms success queries eval features inference net generate events verify checks reuse pending early tries rollback clearance lower jerk length speed acc omega alpha lateral audit_ms wrong",
                        ),
                        **{"p" + str(p): np.percentile(t, p) for p in [50, 90, 95, 99]},
                        **{
                            "by" + str(b): np.mean(s * (t <= b))
                            for b in [20, 35, 50, 100]
                        },
                        **{
                            "q" + str(b): np.mean(s * (col(a, "queries") <= b))
                            for b in [500, 1000, 2000, 5000]
                        }
                    )
                )
                for why, n in Counter(r["reason"] for r in a).items():
                    outcomes.append(dict(**label, key=key, reason=why, n=n))
                if tag == "main":
                    for r in a:
                        r["depthbin"] = str(
                            np.digitize(float(r["initial"]), [-0.15, 0, 0.09])
                        )
                    for field in [
                        "kind",
                        "name",
                        "n",
                        "status",
                        "depthbin",
                        "conflict",
                    ]:
                        for (v,), h in group(a, field).items():
                            strata.append(
                                dict(
                                    split=sp,
                                    key=key,
                                    field=field,
                                    value=v,
                                    n=len(h),
                                    **means(h, "success ms queries")
                                )
                            )
            family = []
            for (
                pair
            ) in "M1:M0 M10:M0 M10:M1 M10:M3 M10:F8 M10:M4 M10:M2 M10:M5 M10:M6fixed M10:M7 M12:M1 M12:M0 M12:Rule2 M13:M12 Top3:M0 Top3:Rule3 M11:M10 M9:Every M9:Aug Every:Aug M8:M4 F8:M1 M6:F0 M6:F12".split():
                l, r = pair.split(":")
                if not (l in methods and r in methods):
                    continue
                a, b = methods[l], methods[r]
                assert np.array_equal(col(a, "seed"), col(b, "seed"))
                y, z = col(a, "success"), col(b, "success")
                dt = col(a, "ms") - col(b, "ms")
                w = int(sum(y > z))
                loss = int(sum(y < z))
                same = y * z > 0
                for i, x in enumerate(a):
                    deltas.append(
                        dict(
                            **label, pair=pair, seed=x["seed"], dt=dt[i], ds=y[i] - z[i]
                        )
                    )
                idx = rng.integers(len(a), size=(2000, len(a)))
                lo, hi = np.percentile(dt[idx].mean(1), [2.5, 97.5])
                sl, sh = np.percentile((y - z)[idx].mean(1), [2.5, 97.5])
                family.append(
                    dict(
                        **label,
                        pair=pair,
                        n=len(a),
                        win=w,
                        loss=loss,
                        tie=len(a) - w - loss,
                        dt=dt.mean(),
                        lo=lo,
                        hi=hi,
                        ds=(y - z).mean(),
                        sl=sl,
                        sh=sh,
                        common=same.sum(),
                        common_dt=dt[same].mean() if same.any() else "",
                        p=binomtest(w, w + loss).pvalue if w + loss else 1
                    )
                )
            highest = 0
            for i, v in enumerate(sorted(family, key=lambda a: a["p"])):
                highest = max(highest, min(1, v["p"] * (len(family) - i)))
                v["holm"] = highest
            paired += family
    for k, a in [
        ("summary", summary),
        ("paired", paired),
        ("differences", deltas),
        ("strata", strata),
        ("outcomes", outcomes),
    ]:
        save(k, a)


def more():
    v = []
    for (sp, k), a in group(read("validation"), "split gate").items():
        h = [x for x in a if x["slack"]]
        v.append(
            dict(
                split=sp,
                gate=k,
                n=len(a),
                slack=col(h, "slack").mean(),
                **means(
                    a, "ms queries wrong safe ref pending depth early reuse segments"
                )
            )
        )
    save("gates", v)
    rows = []
    for sp in ["ID", "hard"]:
        for (seed,), a in group(read("residual_" + sp), "seed").items():
            for field in "fixed segment obstacle".split():
                for method in "linear second trial mlp".split():
                    k = field + "_" + method
                    added = col(a, "added")
                    rows.append(
                        dict(
                            split=sp,
                            model=seed,
                            target=field,
                            method=method,
                            mae=np.average(col(a, k), weights=col(a, "n")),
                            maximum=max(col(a, k + "_max")),
                            over=max(col(a, k + "_over")),
                            risk_recall=added @ col(a, "risk") / max(1, added.sum()),
                            risk_precision=added
                            @ col(a, "risk")
                            / max(1, col(a, "risk").sum()),
                        )
                    )
    save("errors", rows)
    a = read("diagnosis")
    for r in a:
        r["ok"] = int(r["reason"] == "ok")
    save(
        "failure",
        [
            dict(
                split=sp,
                method=k,
                ok=w,
                n=len(u),
                **means(
                    u,
                    "mae fixed drift dominance edge_switch min_switch insufficient added lost predicted actual overshoot oscillation translation yaw",
                )
            )
            for (sp, k, w), u in group(a, "split first ok").items()
        ],
    )


if __name__ == "__main__":
    offline()
    stats()
    more()
