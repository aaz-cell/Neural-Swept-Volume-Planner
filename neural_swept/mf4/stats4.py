"""All attempts enter wall-clock estimates. Block resampling for shared long-trajectory seeds."""

from common4 import *
from collections import defaultdict
from scipy.stats import binomtest


def rows(tag):
    with open(R4 / (tag + ".csv")) as f:
        return list(csv.DictReader(f))


def vec(a, k):
    return np.array([float(r.get(k) or 0) for r in a])


def detail(x, k):
    return {
        k + s: float(y)
        for s, y in zip(
            ["", "_std", "_max", "_median", "_p90", "_p95", "_p99"],
            [x.mean(), x.std(), x.max(), *np.percentile(x, [50, 90, 95, 99])],
        )
    }


def stat(a):
    r = dict(n=len(a), won=int(vec(a, "success").sum()), **detail(vec(a, "ms"), "ms"))
    for k in a[0]:
        if k not in ["key", "name", "reason", "id", "ms"] and any(z[k] for z in a):
            r[k] = vec(a, k).mean()
    r["causes"] = dict(Counter(z["reason"] for z in a))
    for h in [20, 35, 50, 100]:
        r["post" + str(h)] = int(sum((vec(a, "ms") <= h) & (vec(a, "success") == 1)))
    r["safe90"] = int(sum((vec(a, "lower") >= 0.09) & (vec(a, "success") == 1)))
    r["penetration"] = float((-vec(a, "clearance")).clip(0).mean())
    r["fail"] = len(a) - r["won"]
    return r


def pairs(a, b):
    assert [r["id"] for r in a] == [r["id"] for r in b]
    d = vec(a, "success") - vec(b, "success")
    rng = np.random.default_rng(2026)
    blocks = defaultdict(list)
    for i, r in enumerate(a):
        fields = r["id"].split("_")
        blocks[fields[-1] if fields[0] not in ["clear", "hard"] else r["id"]].append(i)
    count = len(blocks)
    ix = rng.integers(count, size=(3000, count))
    weights = np.array(list(map(len, blocks.values())))
    r = dict(
        wins=int(sum(d > 0)),
        losses=int(sum(d < 0)),
        p=binomtest(sum(d > 0), sum(d != 0)).pvalue if d.any() else 1.0,
        saved=1 - vec(a, "ms").mean() / vec(b, "ms").mean(),
        blocks=count,
    )
    for k in ["ms", "success", "lower", "jerk", "queries"]:
        x = vec(a, k) - vec(b, k)
        v = np.array([x[i].sum() for i in blocks.values()])
        r[k] = x.mean()
        r[k + "_lo"], r[k + "_hi"] = np.percentile(
            v[ix].sum(1) / weights[ix].sum(1), [2.5, 97.5]
        )
    return r


def main():
    result = []
    paired = []
    failures = []
    counts = {}
    for tag in [
        "pilot",
        "paired",
        "deadline",
        "length",
        "ablation",
        "fresh",
        "confirm",
        "last",
        "strict",
    ]:
        data = rows(tag)
        counts[tag] = len(data)
        assert len(set((r["id"], r["key"]) for r in data)) == len(data)
        groups = defaultdict(lambda: defaultdict(list))
        for r in data:
            if int(r["success"]):
                assert (
                    float(r["lower"]) > 0
                    and float(r["dynamic"]) <= 1.000001
                    and float(r["join"]) < 1e-7
                )
            else:
                failures.append(
                    dict(
                        tag=tag,
                        id=r["id"],
                        method=r["key"],
                        reason=r["reason"],
                        ms=r["ms"],
                        lower=r["lower"],
                    )
                )
            s = r["id"].split("_")
            labels = [s[0]]
            if s[0] in ["long", "fresh", "confirm", "last", "strict"]:
                labels += [
                    s[0] + "_d" + s[2],
                    s[0] + "_n" + s[1],
                    s[0] + "_" + s[1] + "_" + s[2],
                ]
            elif s[0] in ["clear", "hold"]:
                labels += ["_".join(s[:2])]
            for label in labels:
                groups[label][r["key"]].append(r)
        for k, v in groups.items():
            for key, a in v.items():
                result.append(dict(tag=tag, suite=k, method=key, **stat(a)))
            if len(k.split("_")) >= 3 or (
                "_" in k and k.split("_")[0] in ["clear", "hold"]
            ):
                continue
            for (
                pair
            ) in "Screen:E0 E1:E0 E2:E1 E3:E2 E4:E2 E5:E4 E6:E4 E7:E6 E8:E6 E8:E2 E9:E8 E10:E9 E11:E10 E11:Geo11 E10:Geo10 Geo11:Geo10 E11:E2 Patch:E2 PatchN:Patch Patch:Joint Patch2:Patch Patch2N:Patch2 Patch2:Full2 Patch2:E2 Full2:E2 Fast:E2 Fast:Screen Fast:FullFast FastN:Fast FastQ:Fast Fast:Patch2 Safe:FullSafe SafeN:Safe Safe:E2 Safe:Fast".split():
                a, b = pair.split(":")
                if a in v and b in v:
                    paired.append(
                        dict(tag=tag, suite=k, pair=pair, **pairs(v[a], v[b]))
                    )
    save("summary", result)
    save("effects", paired)
    save("failures", failures)
    dump(R4 / "summary.json", dict(counts=counts, summary=result, pairs=paired))
    micro = []
    for k in range(12):
        for batch in [1, 64]:
            a = [
                v
                for v in rows("bridge")
                if v["method"] == "T" + str(k) and int(v["batch"]) == batch
            ]
            micro.append(dict(k=k, batch=batch, **detail(vec(a, "us_per_row"), "us")))
    save("batch_summary", micro)
    print(counts, len(failures))
    for r in result:
        if (
            r["tag"] == r["suite"]
            or r["tag"] == "paired"
            and r["suite"] in ("clear", "hold")
        ) and r["method"] in (
            "E0",
            "Screen",
            "E2",
            "E3",
            "E4",
            "E6",
            "E8",
            "E9",
            "E10",
            "E11",
            "Geo11",
            "Joint",
            "Patch",
            "Patch2",
            "Patch2N",
            "Full2",
            "FullFast",
            "Fast",
            "FastN",
            "FastQ",
        ):
            print(
                r["tag"],
                r["suite"],
                r["method"],
                r["won"],
                *[
                    round(r[k], 3)
                    for k in [
                        "ms",
                        "ms_median",
                        "ms_p95",
                        "ms_p99",
                        "reduction",
                        "lower",
                        "jerk",
                        "queries",
                    ]
                ],
                r["post35"]
            )


if __name__ == "__main__":
    main()
