from dual6 import *
from scipy.stats import binomtest


def groups(rows, *keys):
    d = defaultdict(list)
    for row in rows:
        d[tuple(row[k] for k in keys)].append(row)
    return d


def avg(a, k):
    v = [float(r[k]) for r in a if r.get(k, "") != ""]
    return np.mean(v) if v else ""


def summarize(a):
    t = np.array([float(r["ms"]) for r in a])
    d = {
        k: avg(a, k)
        for k in a[0]
        if k not in "split key seed name reason kind status action id logs".split()
        and all(not r.get(k) or r[k][0] in "0123456789.-" for r in a)
    }
    d.update(
        count=len(a),
        scenes=len(set(r["seed"] for r in a)),
        sd=t.std(),
        maximum=t.max(),
        ok=sum(int(r["success"]) for r in a),
    )
    d.update({"p" + str(p): np.percentile(t, p) for p in [50, 90, 95, 99]})
    for b in [20, 35, 50, 100]:
        d["by" + str(b)] = np.mean(
            [int(r["success"]) and float(r["ms"]) <= b for r in a]
        )
    for name in ["known", "unknown", "endpoint", "opposed"]:
        u = [
            r
            for r in a
            if (r["opposed"] == "1" if name == "opposed" else r["status"] == name)
        ]
        d[name] = avg(u, "success")
        d[name + "_n"] = len(u)
    d["reuse"] = (d.get("transfer", 0) + d.get("same", 0)) / max(1, d["segments"])
    for field, num, den in [
        ("reuse_match", "matched", "contacts"),
        ("confidence_cond", "confidence", "matched"),
        ("hit_ratio", "hits", "probes"),
        ("use_ratio", "chosen", "network"),
    ]:
        if d.get(den):
            d[field] = d[num] / d[den]
    return d


def stats():
    rng = np.random.default_rng(606)
    summary = []
    diff = []
    pairs = []
    fail = []
    for tag in "oracle main trigger loss grid clock confirm serial gates".split():
        rows = rows6(tag)
        assert not any(int(r["wrong"]) for r in rows)
        for (split, key, x, y), a in groups(
            rows, "split", "key", "outer_cap", "inner_cap"
        ).items():
            u = dict(tag=tag, split=split, key=key, **summarize(a))
            summary.append(u)
            for reason, n in Counter(r["reason"] for r in a).items():
                fail.append(
                    dict(
                        tag=tag,
                        split=split,
                        key=key,
                        outer=x,
                        inner=y,
                        reason=reason,
                        n=n,
                    )
                )
        if tag == "grid":
            continue
        for (split,), a in groups(rows, "split").items():
            methods = groups(a, "key")
            family = []
            for (
                pair
            ) in "B1c:B1 B2c:B2 B2c:B2i Row4:B1c O6:O3 O5:O3 O6:O5 O6:M0 M4:M3 M4:M0 M2:B3 M4:B3 M3:M0 M1:M0 M6:M0 M7:M4 M8:M1 M6:Coarse Coarse:M0 M6:B1i M8:B2i B1i:B1 B2i:B2 M4:B2 N4:M0 Guard:Diag Diag:Coarse RowPD:B1i Row4:B1i Row4:B2i Row4:B4 Row4:RowPD A2:A0 A6:A0 Aug:N2".split():
                l, r = pair.split(":")
                if (l,) not in methods or (r,) not in methods:
                    continue
                d = [groups(methods[k,], "seed") for k in (l, r)]
                assert d[0].keys() == d[1].keys()
                labels = dict(tag=tag, split=split, pair=pair)
                delta = []
                common = []
                w = z = 0
                for seed in sorted(d[0]):
                    (t, s), (v, h) = [
                        [avg(g[seed], f) for f in ("ms", "success")] for g in d
                    ]
                    w += s > h
                    z += s < h
                    delta.append(t - v)
                    if s == h == 1:
                        common.append(t - v)
                    diff.append(dict(**labels, seed=seed, dt=t - v, ds=s - h))
                n = len(delta)
                lo, hi = np.percentile(
                    rng.choice(delta, (2000, n)).mean(1), [2.5, 97.5]
                )
                family.append(
                    dict(
                        **labels,
                        n=n,
                        w=w,
                        tie=n - w - z,
                        l=z,
                        p=binomtest(w, w + z).pvalue if w + z else 1,
                        dt=np.mean(delta),
                        lo=lo,
                        hi=hi,
                        common=len(common),
                        dt_common=np.mean(common) if common else ""
                    )
                )
            m = 0
            for j, item in enumerate(sorted(family, key=lambda x: x["p"])):
                m = max(m, min(1, item["p"] * (len(family) - j)))
                item["holm"] = m
            pairs.extend(family)
    for k, v in [
        ("summary", summary),
        ("paired", pairs),
        ("differences", diff),
        ("outcomes", fail),
    ]:
        save6(k, v)
    save6(
        "errors",
        [
            dict(
                model=k,
                steps=j,
                **{f: avg(g, f) for f in "lambda_mae z_mae kkt gap".split()}
            )
            for (k, j), g in groups(rows6("accuracy"), "model", "steps").items()
        ],
    )


if __name__ == "__main__":
    stats()
