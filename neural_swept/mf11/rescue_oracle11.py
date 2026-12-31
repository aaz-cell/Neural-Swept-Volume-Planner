"""Counterfactual search costs for a new local-segment path after QP failure.
All oracle calls are offline and are never returned as actions or motions.
"""

from local11 import *
from solid_data11 import samples


def estimate(split, n):
    pin()
    raw = []
    for index, (g, m, sc) in enumerate(samples(split, n)):
        p0, _ = pipeline(g, sc, "censor")
        # The fixed end state or a portal cut is shared across all schedules.
        records = {"decline": p0}
        if not p0["success"] and p0["reason"] not in (
            "timeout",
            "endpoint",
            "disconnected",
        ):
            for k in np.random.default_rng(110037 + index).permutation(
                ["axis", "eight", "phase", "together"]
            ):
                k = str(k)
                r, _ = rescue(g, sc, k)
                records[k] = r
        for k, v0 in records.items():
            raw.append(
                dict(
                    uid=m["uid"],
                    map=m["map"],
                    name=m["name"],
                    dataset=m["dataset"],
                    method=k,
                    **v0,
                )
            )
        if index % 100 == 0:
            print(index, len(raw), flush=True)
    write(OUT / f"selection_{split}.csv", raw)


def report(split):
    v = read(OUT / f"selection_{split}.csv")
    out = []
    sizes = collections.Counter()
    byid = group(v, "uid")
    choices = ["decline", "axis", "eight", "phase", "together"]
    for method in choices + ["ideal", "ideal_queries", "allow_all"]:
        a = []
        for uid, part in byid.items():
            cand = {r["method"]: r for r in part}
            if method == "decline" and len(part) > 1:
                sizes[tuple(k for k in choices if int(cand[k]["success"]))] += 1
            if len(cand) == 1:
                r = part[0]
            elif method in ("ideal", "ideal_queries", "allow_all"):
                r = min(
                    part,
                    key=lambda x: (
                        -int(x["success"]),
                        float(x["queries" if method == "ideal_queries" else "ms"]),
                    ),
                )
            else:
                r = cand[method]
            if method == "allow_all":
                r = dict(
                    r,
                    ms=sum(float(x["ms"]) for x in part),
                    queries=sum(int(x["queries"]) for x in part),
                    audit_ms=sum(float(x["audit_ms"]) for x in part),
                )
            a.append(r)
        d = dict(
            method=method,
            n=len(a),
            ok=sum(int(x["success"]) for x in a),
            only_if_failed=sum(int(x["repair_front"]) for x in a),
        )
        for k in ["ms", "queries", "audit_ms"]:
            d[k] = np.mean([float(x[k]) for x in a])
        out.append(d)
        print(d)
    print("patterns", sizes)
    write(OUT / f"selection_{split}_summary.csv", out)


if __name__ == "__main__":
    k = sys.argv[1]
    if not (OUT / f"selection_{k}.csv").exists():
        estimate(k, dict(pilot=300, oracle=900)[k])
    report(k)
