"""Within-session B4 vs B2, same map-cluster resampling across tasks."""

from collections import Counter
import numpy as np
from scipy.stats import binomtest

from replay12 import OUT, read
from protocol import write, group


def effects(label, rows):
    paired = np.array([[int(r[k]) for k in ("b2", "b4")] for r in rows])
    change = np.diff(paired, axis=1).ravel()
    won, lost = map(int, ((change > 0).sum(), (change < 0).sum()))
    result = dict(group=label, n=len(rows), b2=int(paired[:, 0].sum()),
                  b4=int(paired[:, 1].sum()), won=won, lost=lost, delta=change.mean(),
                  exact_task_p=(binomtest(won, won + lost, .5).pvalue if won + lost else 1.))
    # Bootstrap whole maps. Do not count 100 queries on one bitmap as 100 maps.
    rng = np.random.default_rng(121120)
    bymap = group(rows, "dataset", "map")
    clusters = np.array([[sum(int(r["change"]) for r in v), len(v)] for v in bymap.values()])
    m = len(clusters)
    result["maps"] = m
    if m >= 2:
        scores = []
        for _ in range(100):
            boot = clusters[rng.integers(m, size=(100, m))].sum(1)
            scores.extend(boot[:, 0] / boot[:, 1])
        result["low95"], result["high95"] = np.percentile(scores, [2.5, 97.5])
    return result


def main():
    path = OUT / "tables"
    arms = []
    for key in ("base_joint", "gate_joint"):
        tag = key + "_original"
        data = {r["uid"]: r for r in read(OUT / (tag + ".csv"))}
        audits = {r["uid"]: r for r in read(path / tag / "paired_frozen.csv")}
        if len(data) != 3050 or set(data) != set(audits):
            raise ValueError("lost window")
        for uid, r in data.items():
            r["initial_status"] = audits[uid]["initial"]
            r["window_evidence"] = audits[uid]["window_evidence"]
            if r["success"] != audits[uid]["success"]:
                raise ValueError(uid)
        arms.append(data)
    a, b = arms
    pairs = []
    for uid, x in a.items():
        y = b[uid]
        change = int(y["success"]) - int(x["success"])
        pairs.append(dict(
            uid=uid, dataset=x["dataset"], map=x["map"], name=x["name"],
            initial=x["initial_status"], window_evidence=x["window_evidence"],
            b2=x["success"], b4=y["success"], change=change,
            b2_reason=x["reason"], b4_reason=y["reason"],
            b2_ms=x["ms"], b4_ms=y["ms"], b4_inserted=int(y["inserted"] or 0),
            b4_front=int(y["repair_front"] or 0), b4_first_result=y["initial"],
            b4_new_knots=y.get("new_knots", ""),
            identical=int(x["coef_sha"] == y["coef_sha"]) if x["coef_sha"] and y["coef_sha"] else "",
        ))
    strict = [r for r in pairs if r["initial"] in ("interior", "knot")]
    if len(strict) != 3044:
        raise ValueError("initial trajectory population mismatch")
    write(path / "B4_vs_B2.csv", pairs)
    counts = Counter((r["initial"], r["window_evidence"], r["b2_reason"], r["b4_reason"],
                      int(r["b4_inserted"] > 0), r["b4_front"]) for r in pairs)
    write(path / "B4_vs_B2_causes.csv", [dict(
        initial=i, evidence=e, b2_reason=x, b4_reason=y, insertion=s, front=p,
        count=n) for (i, e, x, y, s, p), n in sorted(counts.items())])
    stats = [effects("all", pairs), effects("initial_witness", strict)]
    stats += [effects(k[0], sub) for k, sub in sorted(group(pairs, "dataset").items())]
    write(path / "B4_vs_B2_stats.csv", stats)
    print((path / "B4_vs_B2_stats.csv").read_text())


if __name__ == "__main__":
    main()
