"""Join the two posterior laser feasibility ledgers. No online trial is amended.
Check all new certificates. A row per original problem and scope, independent
of the number of positive proposals, different polynomial encodings or runs.
"""

from collections import Counter
from pathlib import Path
import os, time, json
from protocol import OUT, sha, read, write, dump, group, parallel
from laserbook11 import audit
from extension11 import inputs
from charge11 import load_case
import numpy as np

S = json.loads(Path(__file__).with_suffix(".json").read_text())
report = OUT / "tables" / "provenance"
cache = OUT / "provenance"


def terms(records):
    return {(r["uid"], r["part"]): r for r in records}


def key(r):
    return r["uid"], r["part"]


def review(job):
    k, b, rows = job
    if rows[0]["uid"].startswith("bonn."):
        g, body, sc = load_case(rows[0]["uid"])
        assert all(r["uid"] == rows[0]["uid"] for r in rows)
        lookup = {rows[0]["uid"]: (sc, sc[1][[0, -1]])}
    else:
        g, body, d = inputs(k, b)
        lookup = {m["uid"]: (sc, ep) for m, sc, _, ep in d}
    checked = []
    for r in rows:
        sc, ep = lookup[r["uid"]]
        file = OUT / r["source"] / r["archive"]
        if r.get("saved_sha"):
            assert sha(file) == r["saved_sha"]
        tag = r["uid"] + "_" + r["part"] + "_" + r["coef_sha"] + ".csv"
        marker = cache / tag
        if not marker.exists():
            tic = time.perf_counter()
            v = audit(g, sc, body, ep, r)
            write(
                marker,
                [
                    dict(
                        **v,
                        coef_sha=r["coef_sha"],
                        review_ms=1000 * (time.perf_counter() - tic)
                    )
                ],
            )
        (v,) = read(marker)
        assert v["coef_sha"] == r["coef_sha"] and v["agreed"] == "1"
        checked.append(dict(uid=r["uid"], part=r["part"], source=r["source"], **v))
    print("reviews", k, b, len(rows), flush=True)
    return checked


def pulse_comparison(pulses):
    a = []
    for (uid, l, passes), batch in group(pulses, "uid", "level", "reduction").items():
        y = {r["scheme"]: r for r in batch}
        assert set(y) == {"cubic", "quintic"} and len(batch) == 2
        assert len({(r["input"], r["points"], r["allocated"]) for r in batch}) == 1
        x = dict(
            uid=uid,
            level=l,
            passes=passes,
            points=batch[0]["points"],
            allocated=batch[0]["allocated"],
        )
        for law, r in y.items():
            x[law + "_time"] = r["minimum"]
            x[law + "_cause"] = r["reason"]
            x[law + "_ok"] = int(r["reason"] == "ok")
            x[law + "_first"] = int(r["reason"] == "ok" and r["subdivision"] == "1")
            x[law + "_jerk"] = r.get("jerk", "")
        a.append(x)
    write(report / "time_laws.csv", a)
    b = []
    for tag, m in [("all", a)] + [
        (str(l), [r for r in a if r["level"] == str(l)]) for l in [0, 1]
    ]:
        for law in ["quintic", "cubic"]:
            if not m:
                continue
            groups = group(m, "uid")
            b.append(
                dict(
                    level=tag,
                    law=law,
                    tasks=len(groups),
                    trials=len(m),
                    passed=sum(x[law + "_ok"] for x in m),
                    no_extra_split=sum(x[law + "_first"] for x in m),
                    tasks_retimed=sum(
                        any(z[law + "_ok"] for z in w) for w in groups.values()
                    ),
                    tasks_unsplit=sum(
                        any(z[law + "_first"] for z in w) for w in groups.values()
                    ),
                    too_long=sum(x[law + "_cause"] == "duration" for x in m),
                    inconclusive=sum(x[law + "_cause"] == "verification" for x in m),
                )
            )
    write(report / "time_comparison.csv", b)
    print("time laws", b[:2], flush=True)


def summarize(name, records):
    stats = []
    for part in ("window", "route"):
        pool = [r for r in records if r["part"] == part and r["front"] != "endpoint"]
        for dim in ("all", "map", "name"):
            for (k,), batch in (
                group(pool, dim).items() if dim != "all" else [(("all",), pool)]
            ):
                count = Counter(r["outcome"] for r in batch)
                assert not (set(count) - set(S["labels"]))
                row = dict(
                    cohort=name,
                    part=part,
                    group=dim,
                    key=k,
                    n=len(batch),
                    **{a: count[a] for a in S["labels"]}
                )
                row["lower"] = row["constructed"]
                row["upper"] = row["constructed"] + row["undetermined"]
                stats.append(row)
                if dim == "all":
                    print(row, flush=True)
    write(report / (name + ".csv"), records)
    write(OUT / "tables" / name / "closure_posterior.csv", stats)
    return stats


def main():
    extended = read(OUT / "spliceproof.csv")
    baseline = read(OUT / "bonn/closed.csv")
    base = terms(baseline + extended)
    assert len(base) == len(baseline) + len(extended) == sum(S["entry_counts"])
    for r in base.values():
        r["previous"] = r["outcome"]
    pulse = read(OUT / "pulse_0.csv") + read(OUT / "pulse_1.csv")
    pulse_comparison(pulse)
    turns = read(OUT / "charge.csv")
    positives = [r for r in pulse + turns if r["outcome"] == "constructed"]
    # Prefer an already complete automated proof. Replace the labelled
    # manual reference only if a verified automatic construction exists.
    added = []
    for r in positives:
        previous = base[key(r)]
        assert (
            previous["outcome"] in ("undetermined", "constructed")
            and r["agreed"] == "1"
        )
        if previous["outcome"] == "constructed" and previous["method"] != "manual_slit":
            continue
        wanted = [
            "method",
            "source",
            "archive",
            "record",
            "saved_sha",
            "coef_sha",
            "from_stage",
            "agreed",
            "dynamics",
            "lower",
            "duration",
            "native",
            "integer",
            "geos",
            "outcome",
            "error",
            "n",
            "subdivision",
        ]
        added.append(
            dict(
                uid=r["uid"],
                part=r["part"],
                before=previous["outcome"],
                prior=previous.get("method", ""),
                stage=r["from_stage"],
                method=r["method"],
            )
        )
        previous.update({k: r[k] for k in wanted})
        previous["review_ms"] = ""
    write(report / "added.csv", added)
    selections = [r for r in extended if r["outcome"] == "constructed"]
    targets = list(
        {(key(r), r["coef_sha"]): r for r in selections + positives}.values()
    )
    batches = group(
        [dict(**r, cohort=r["uid"].split(".")[0]) for r in targets],
        "cohort",
        "map",
        "name",
    )
    jobs = [(i, j, v) for (_, i, j), v in batches.items() if v]
    reports = [
        v
        for p in parallel(review, jobs, min(4, int(os.environ.get("WORKERS", 2))))
        for v in p
    ]
    by_id = {(key(r), r["coef_sha"]): r for r in reports}
    assert len(by_id) == len(targets) == len(reports)
    write(report / "checks.csv", reports)
    for r in base.values():
        if r["outcome"] != "constructed":
            continue
        rec = by_id.get((key(r), r["coef_sha"]))
        if rec:
            r["review_ms"] = rec["review_ms"]
        assert r["agreed"] == "1" and r["integer"] == "ok" and float(r["lower"]) >= 0.09
    summary = summarize("laserhold", extended) + summarize("bonn", baseline)
    write(report / "summary.csv", summary)
    allrows = baseline + extended
    write(
        report / "remaining.csv", [x for x in allrows if x["outcome"] == "undetermined"]
    )
    print("added", len(added), "distinct checks", len(reports), flush=True)


if __name__ == "__main__":
    main()
