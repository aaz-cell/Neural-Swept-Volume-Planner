from base10 import *
from scipy.stats import binomtest


def groups(data, *keys):
    d = defaultdict(list)
    for r in data:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def col(data, key):
    return np.array([float(r.get(key) or 0) for r in data])


def summarize(data, *keys):
    for k, g in groups(data, *keys).items():
        a = {**dict(zip(keys, k)), "n": len(g), "ok": int(col(g, "success").sum())}
        for (
            v
        ) in "steps queries ms over clearance length jerk acc speed omega lateral features inference conflict_ms events verify audit_ms qp_ms area_ms grid_calls total_ms front_ms".split():
            a[v] = np.mean(col(g, v))
        a.update(
            zip(
                ["p50", "p90", "p95", "p99", "max"],
                np.percentile(col(g, "ms"), [50, 90, 95, 99, 100]),
            )
        )
        a.update(
            timeout=sum(r["reason"] == "timeout" for r in g),
            wrong=col(g, "wrong").sum(),
            first=sum(r["steps"] == "1" and r["success"] == "1" for r in g),
            unresolved=sum("unresolved" in str(r) for r in g),
            witness=sum(r.get("grid_reason") == "witness" for r in g),
            point_collision=sum(float(r["clearance"]) <= 0 for r in g),
            point_gap=sum(float(r["clearance"]) < 0.09 for r in g),
        )
        yield a


def compare(data, public=False):
    rng = np.random.default_rng(708)
    tests = []
    detail = []
    for a, b in [
        ("C5", "B5"),
        ("C5", "B2"),
        ("C5", "B3"),
        ("C5", "C0"),
        ("C5", "C4"),
        ("C6", "C5"),
        ("C6", "B2"),
        ("C6", "B5"),
    ]:
        by = groups(data, "dataset", "map", "id") if public else groups(data, "idx")
        x = []
        y = []
        clusters = defaultdict(list)
        for key, g in by.items():
            d = {r["method"]: r for r in g}
            l, r = d[a], d[b]
            x.append(l)
            y.append(r)
            clusters[key[:-1] if public else key].append(
                int(l["success"]) - int(r["success"])
            )
        u = col(x, "success")
        v = col(y, "success")
        win = sum(u > v)
        loss = sum(u < v)
        c = np.array([[sum(t), len(t)] for t in clusters.values()])
        sums = c[rng.integers(len(c), size=(3000, len(c)))].sum(1)
        lo, hi = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
        tests.append(
            dict(
                a=a,
                b=b,
                win=win,
                loss=loss,
                net=win - loss,
                delta=(u - v).mean(),
                lo=lo,
                hi=hi,
                p=binomtest(win, win + loss).pvalue if win + loss else 1,
            )
        )
        for label, index in [
            ("both", u * v > 0),
            ("all", u >= 0),
            ("failed", (u + v) == 0),
        ]:
            if index.any():
                detail.append(
                    dict(
                        a=a,
                        b=b,
                        group=label,
                        n=sum(index),
                        **{
                            k: np.mean((col(x, k) - col(y, k))[index])
                            for k in [
                                "ms",
                                "jerk",
                                "length",
                                "queries",
                                "steps",
                                "clearance",
                            ]
                        }
                    )
                )
    prev = 0
    for i, r in enumerate(sorted(tests, key=lambda r: r["p"])):
        prev = max(prev, min(1, r["p"] * (len(tests) - i)))
        r["holm"] = prev
    return tests, detail


def oracle(tag):
    rows = []
    for (i,), g in groups(table(tag), "id").items():
        m = g[0]
        s = {r["branch"]: int(r["ok"]) for r in g}
        a = "A" + m["long"]
        k = lambda b: s.get(b, s["A0"])
        row = dict(
            idx=i,
            name=m["name"],
            split=m["sp"],
            long=k(a),
            fixed=k("A3"),
            maxK=m["maxK"],
            lp=m["lp"],
            slack=m["slack"],
            rank=m["rank"],
            conflict="high" if float(m["maxK"]) > 0.5 else "low",
            active=int(len(g) > 1),
        )
        for key in "APZ":
            vs = [r for r in g if r["branch"].startswith(key)]
            row[key] = max((int(r["ok"]) for r in vs), default=s["A0"])
            row[key + "cost"] = col(vs, "ms").sum()
            for n in [1, 2, 4, 8, 12]:
                row[key + str(n)] = max((int(r["ok"]) for r in vs[:n]), default=s["A0"])
        for h in [4, 12, 16]:
            row["long" + str(h)] = k("K" + str(h) + a)
        rows.append(row)
    write(tag + "_coverage", rows)
    return {r["idx"]: r for r in rows}


def public(tag):
    data = table(tag)
    repair = [r for r in data if r["front"] == "repair"]
    write(tag + "_time", list(summarize(repair, "method", "dataset")))
    for level in [("dataset", "map"), ("dataset",), ("name",), ()]:
        out = []
        for key, g in groups(data, "method", *level).items():
            f = Counter(r["front"] for r in g)
            valid = len(g) - f["endpoint"]
            R = [r for r in g if r["front"] == "repair"]
            out.append(
                dict(
                    **dict(zip(("method",) + level, key)),
                    tasks=len(g),
                    valid=valid,
                    repair=len(R),
                    direct=f["direct"],
                    ok=int(sum(col(R, "success"))),
                    plan=int(sum(col(g, "plan_ok"))),
                    point=sum(col(R, "point_ok")),
                    wrong=sum(col(R, "wrong")),
                    timeout=sum(r["reason"] == "timeout" for r in R),
                    macro=(
                        np.mean(
                            [
                                col(v, "success").mean()
                                for v in groups(R, "dataset", "map").values()
                            ]
                        )
                        if R
                        else ""
                    )
                )
            )
        write(tag + "_" + ("_".join(level) or "all"), out)
    macro = []
    for (m,), v in groups(data, "method").items():
        mr = [r for r in v if r["front"] == "repair"]
        valid = [r for r in v if r["front"] != "endpoint"]
        for group, key in [(mr, "success"), (valid, "plan_ok")]:
            macro.append(
                dict(
                    method=m,
                    target=key,
                    micro=col(group, key).mean(),
                    maps=np.mean(
                        [
                            col(g, key).mean()
                            for g in groups(group, "dataset", "map").values()
                        ]
                    ),
                    datasets=np.mean(
                        [col(g, key).mean() for g in groups(group, "dataset").values()]
                    ),
                )
            )
    write(tag + "_macro", macro)
    for n, rows in zip(["pairs", "quality"], compare(repair, True)):
        write(tag + "_" + n, rows)
    barnrows = [r for r in repair if r["dataset"] == "barn"]
    bins = np.quantile(col(barnrows, "difficulty"), [0.333, 0.667])
    for r in barnrows:
        r["tier"] = np.searchsorted(bins, float(r["difficulty"]))
    write(tag + "_tier", list(summarize(barnrows, "method", "tier")))


if __name__ == "__main__":
    oracle("dev")
    meta = oracle("test")
    public("public")
    if (O / "timed.csv").exists():
        public("timed")
    if (O / "confirm.csv").exists():
        public("confirm")
    if (O / "more.csv").exists():
        write("pinned", table("confirm") + table("more"))
        public("pinned")
    if (O / "regression.csv").exists():
        write("regression_summary", list(summarize(table("regression"), "method")))
    if (O / "frozen_steps.csv").exists():
        write("seeds", list(summarize(table("frozen_steps"), "method", "network")))
    data = table("paired")
    for r in data:
        r["conflict"] = meta[r["idx"]]["conflict"]
    for n, rows in zip(["pairs", "quality"], compare(data)):
        write(n, rows)
    for name in ["method", "split", "conflict", "name", "success"]:
        write(
            "by_" + name,
            list(
                summarize(data, *(["method"] if name == "method" else ["method", name]))
            ),
        )
    write("legacy", list(summarize(table("baseline"), "method")))
    if (O / "extra.csv").exists():
        keys = ["method", "budget", "K", "limit", "network"]
        # The C5 35ms group also appears in the mask ablation. Keep first execution per scene.
        extra = [v[0] for v in groups(table("extra"), "idx", *keys).values()]
        write("ablations", list(summarize(extra, *keys)))
    if (O / "shape.csv").exists():
        write("shape_summary", list(summarize(table("shape"), "method", "shape")))
    if (O / "transfer.csv").exists():
        trans = [r for r in table("transfer") if r["front"] == "repair"]
        write("transfer_summary", list(summarize(trans, "method")))
        write("transfer_dataset", list(summarize(trans, "method", "dataset")))
