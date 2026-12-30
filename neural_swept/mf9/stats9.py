from core9 import *
from scipy.stats import rankdata

rng = np.random.default_rng(991)


def method(r):
    return r["sel"] + "_" + r["key"] + ("_4" if r["total"] == "4" else "")


def stats(tag):
    groups = defaultdict(lambda: defaultdict(dict))
    totals = Counter()
    for r in table(tag):
        if r.get("frontend") == "no_path":
            continue
        for sp in ["ALL", r["split"]]:
            groups[sp, r["cap"], r["model"]][method(r)][r["split"], r["seed"]] = r
        totals["n"] += 1
        totals["ok"] += int(r["success"])
        totals["wrong"] += int(r["wrong"])
    summary = []
    pairs = []
    for (sp, cap, seed), group in groups.items():
        for key, d in group.items():
            n = len(d)

            def col(k):
                return np.array([float(r[k]) for r in d.values()])

            y = col("success")
            t = col("ms")
            row = dict(
                tag=tag,
                split=sp,
                method=key,
                cap=cap,
                seed=seed,
                n=n,
                hits=y.sum(),
                rate=y.mean(),
                p50=np.median(t),
                p90=np.percentile(t, 90),
                p95=np.percentile(t, 95),
                p99=np.percentile(t, 99),
                overrun=(col("over") > 0).sum(),
                lower_min=col("lower")[y > 0].min(initial=np.inf),
            )
            for (
                c
            ) in "steps ms features inference progress events decision calls_nn generate verify queries audit_ms over".split():
                row[c] = col(c).mean()
            for c in "steps jerk length lateral speed acc curvature clearance".split():
                row[c + "_ok"] = col(c)[y > 0].mean() if y.sum() else ""
            for name in ["local", "known"]:
                ix = [
                    r.get("status")
                    in (["local"] if name == "local" else ["local", "global", "known"])
                    for r in d.values()
                ]
                row[name] = sum(ix)
                row[name + "_ok"] = y[ix].sum()
            summary.append(row)
            if tag not in ["main", "serial", "history", "seeds9", "cross", "external"]:
                continue
            for ref in {
                "7_Long": ["1_Long", "0_Long", "2_Long", "6_Long", "6_Top2", "7_M9old"],
                "7_Value": ["7_Long", "7_R7"],
                "7_Trigger": ["7_Long"],
                "0_Long": ["0_Long_4"],
            }.get(key, []):
                if ref not in group:
                    continue
                b = group[ref]
                diff = y - [int(b[k]["success"]) for k in d]
                win = int(sum(diff > 0))
                loss = int(sum(diff < 0))
                dt = t - [float(b[k]["ms"]) for k in d]
                both = (diff == 0) & (y == 1)
                boot = rng.multinomial(
                    n, np.array([win, loss, n - win - loss]) / n, 4000
                )
                lo, hi = np.percentile((boot[:, 0] - boot[:, 1]) * 100 / n, [2.5, 97.5])
                times = np.concatenate(
                    [rng.choice(dt, (100, n)).mean(1) for _ in range(10)]
                )
                pairs.append(
                    dict(
                        tag=tag,
                        split=sp,
                        seed=seed,
                        method=key,
                        ref=ref,
                        n=n,
                        win=win,
                        loss=loss,
                        tie=n - win - loss,
                        pp=100 * diff.mean(),
                        lo=lo,
                        hi=hi,
                        p=binomtest(win, loss + win).pvalue if win + loss else 1,
                        dt=dt.mean(),
                        tlo=np.percentile(times, 2.5),
                        thi=np.percentile(times, 97.5),
                        common=both.sum(),
                        common_dt=dt[both].mean() if both.any() else "",
                    )
                )
    adj = 0
    for h, r in enumerate(sorted(pairs, key=lambda r: r["p"])):
        adj = max(adj, min(1, r["p"] * (len(pairs) - h)))
        r["holm"] = adj
    for r in summary:
        if r["split"] == "ALL":
            r["macro"] = np.mean(
                [
                    x["rate"]
                    for x in summary
                    if x["split"] != "ALL"
                    and all(x[k] == r[k] for k in ("method", "cap", "seed"))
                ]
            )
    print(tag, totals, flush=True)
    return summary, pairs


def diagnostics():
    out = []
    for tag in ["train9", "val9", "hold9", "aug", "two"]:
        if not (O / (tag + ".csv")).exists():
            continue
        d = table(tag)
        if tag == "two":
            write(
                "two_summary",
                [
                    dict(
                        seed=k,
                        hits=sum(int(r["success"]) for r in d if r["seed"] == k),
                        branches=sum(r["seed"] == k for r in d),
                    )
                    for k in set(r["seed"] for r in d)
                ],
            )
            continue
        Y = np.load(O / (tag + ".npz"))["Y"]
        rows = d[::6]
        if tag == "aug":
            continue
        for h in [2, 4, 6, 8]:
            idx = [int(r["h"]) == h for r in rows]
            u = Y[idx]
            for rem in [1, 2, 4, 8]:
                y = (u[:, :, 0] > 0) & (u[:, :, 1] <= rem)
                for a in range(6):
                    out.append(
                        dict(
                            tag=tag,
                            h=h,
                            rem=rem,
                            n=len(u),
                            action=a,
                            hits=y[:, a].sum(),
                            unique=(y[:, a] & (y.sum(1) == 1)).sum(),
                            oracle=y.any(1).sum(),
                            enum_ms=u[:, :, 2].sum(),
                            ideal_ms=np.where(y, u[:, :, 2], np.inf)
                            .min(1)[y.any(1)]
                            .sum(),
                            lost_continue=(~y[:, a] & y[:, 0]).sum(),
                            rescued=(y[:, a] & ~y[:, 0]).sum(),
                        )
                    )
        if tag == "hold9":
            y = (Y[:, :, 0] > 0) & (Y[:, :, 1] <= 4)
            fields = []
            for (
                k
            ) in "v v0 ratio rel mean2 mean3 trend added gone sat cos deficit rho limited contacts".split():
                v = np.array([float(r[k]) for r in rows])
                a = y[:, 0]
                n = a.sum()
                fields.append(
                    dict(
                        name=k,
                        success=v[a].mean(),
                        failure=v[~a].mean(),
                        auc=(rankdata(v)[a].sum() - n * (n + 1) / 2)
                        / (n * (len(v) - n)),
                    )
                )
            write("diagnostics", fields)
            write(
                "overlap",
                [
                    dict(
                        i=i,
                        j=j,
                        both_fail=(~y[:, i] & ~y[:, j]).sum(),
                        rescue=(~y[:, i] & y[:, j]).sum(),
                    )
                    for i, j in it.permutations(range(6), 2)
                ],
            )
    write("scheduling_oracle", out)


if __name__ == "__main__":
    diagnostics()
    data = [
        stats(t)
        for t in "main cross budget seeds9 query history serial ablate factors external confirm freeze native".split()
        if (O / (t + ".csv")).exists()
    ]
    write("summary", [r for a, _ in data for r in a])
    write("paired", [r for _, a in data for r in a])
