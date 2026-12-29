from base8 import *
from collections import defaultdict

rng = np.random.default_rng(882)
summary = []
paired = []
freq = []


def stats(tag):
    by = defaultdict(dict)
    for r in table(tag):
        for sp in [r["split"], "ALL"]:
            by[sp, r["method"], r["model"], r["cap"]][r["seed"]] = r
    for (sp, key, model, cap), rows in by.items():
        n = len(rows)

        def get(k):
            return np.array([float(r[k]) for r in rows.values()])

        y = get("success")
        ms = get("ms")
        assert not get("wrong").any()
        f = get("first") == 1
        known = np.array([r["status"] in ["local", "global"] for r in rows.values()])
        local = np.array([r["status"] == "local" for r in rows.values()])
        a = dict(
            tag=tag,
            split=sp,
            method=key,
            model=model,
            cap=cap,
            n=n,
            hits=int(y.sum()),
            first=f.sum(),
            rescue=y[~f].sum(),
            retry=(get("tries") > 1).sum(),
            timeouts=sum(r["reason"] == "timeout" for r in rows.values()),
            known=known.sum(),
            known_hits=y[known].sum(),
            local=local.sum(),
            local_hits=y[local].sum(),
            p50=np.median(ms),
            p95=np.percentile(ms, 95),
            p99=np.percentile(ms, 99),
            min_safe=get("lower")[y > 0].min(initial=np.inf),
        )
        for (
            name
        ) in "ms steps queries features inference verify generate events new leak shift audit_ms jerk speed acc lateral length clearance".split():
            a[name] = get(name).mean()
        summary.append(a)
        if tag == "main":
            for action, num in Counter(r["actions"] for r in rows.values()).items():
                freq.append(
                    dict(
                        split=sp,
                        key=key,
                        actions=action,
                        total=num,
                        accepted=sum(
                            int(r["success"])
                            for r in rows.values()
                            if r["actions"] == action
                        ),
                    )
                )
        if tag not in ["main", "confirm", "repeat"]:
            continue
        contrasts = (
            {
                "M8": ["B7", "B9"],
                "M6": ["B6"],
                "M5": ["B0", "B2"],
                "M11": ["B4", "B5"],
                "M9": ["M8", "B7"],
            }
            if tag != "repeat"
            else {
                "M9": ["Geo", "Wide", "Fixed", "LegacyContinue", "Old"],
                "M11": ["Geo", "Wide", "Fixed", "LegacyContinue", "Old"],
            }
        )
        for ref in contrasts.get(key, []):
            b = by[sp, ref, model, cap]
            diff = y - [int(b[k]["success"]) for k in rows]
            both = (y == 1) & (diff == 0)
            dt = ms - [float(b[k]["ms"]) for k in rows]
            win, loss = (diff > 0).sum(), (diff < 0).sum()
            boots = rng.multinomial(n, [win / n, loss / n, 1 - (win + loss) / n], 5000)
            ci = np.percentile((boots[:, 0] - boots[:, 1]) * 100 / n, [2.5, 97.5])
            paired.append(
                dict(
                    tag=tag,
                    split=sp,
                    key=key,
                    ref=ref,
                    n=n,
                    win=win,
                    loss=loss,
                    tie=n - win - loss,
                    pp=diff.mean() * 100,
                    lo=ci[0],
                    hi=ci[1],
                    p=binomtest(win, win + loss).pvalue if win + loss else 1,
                    dt=dt.mean(),
                    common=both.sum(),
                    common_ms=dt[both].mean() if both.any() else "",
                    common_jerk=(
                        (get("jerk") - [float(b[k]["jerk"]) for k in rows])[both].mean()
                        if both.any()
                        else ""
                    ),
                )
            )


for tag in "main full clock extra seed confirm repeat".split():
    if (O / (tag + ".csv")).exists():
        stats(tag)
for tag in set(r["tag"] for r in paired):
    family = sorted([r for r in paired if r["tag"] == tag], key=lambda r: r["p"])
    h = 0
    for k, r in enumerate(family):
        h = max(h, min(1, r["p"] * (len(family) - k)))
        r["holm"] = h
write("summary", summary)
write("paired", paired)
write("frequency", freq)
d = defaultdict(list)
for r in table("oracle"):
    d[r["split"], r["seed"], r["alg"]].append(r)
write(
    "search_curve",
    [
        dict(
            split=sp,
            seed=seed,
            alg=alg,
            k=k,
            hit=max(x["success"] for x in a[:k]),
            ms=sum(float(x["ms"]) for x in a[:k]),
            queries=sum(float(x["queries"]) for x in a[:k]),
        )
        for (sp, seed, alg), a in d.items()
        for k in [1, 2, 4, 8, 12, 16, 32, 64, 128]
    ],
)
