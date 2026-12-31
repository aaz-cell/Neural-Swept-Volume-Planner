"""Separate remediation of a verified deficit from resolving a legacy rejection.

The launch set, front table, deadlines and all outputs stay unchanged.
"""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from protocol import OUT, read, group, write, sha, dump, partition, old, certify
from stats11 import paired, holm
from route11 import prepare, path10, fit10

TARGET = OUT / "tables" / "before"
PROCEDURES = ["oneclock_original", "uniform_original", "jointcover_original"]
SEED = 121650


def review(records):
    labels = {k for k, v in records.items() if v == "verified"}
    frozen = {r["uid"]: r for r in read(OUT / "frozen.csv")}
    rows = []
    for job in old.spec():
        d, f, name = job
        relevant = [k for k in labels if k.startswith(f"{d}.{f}.")]
        if not relevant:
            continue
        g, tasks = prepare(job)
        tasks = {z[0]: z for z in tasks}
        for uid in sorted(relevant):
            r = frozen[uid]
            seq = path10(g, tasks[int(r["id"])])
            q, t, c, chunks = fit10(g, *seq)
            i = int(r["block"])
            v = chunks[i]
            later = v[-1] + 1
            b = partition(name)[0]
            row = dict(
                uid=uid,
                dataset=d,
                body=name,
                chunk=i,
                n=len(chunks),
                segments=len(v),
                remaining=len(t) - later,
            )
            for depth in (11, 14, 20):
                w, lo, hi, n = certify(g, b, c[v], t[v], depth=depth)
                for k, a in [
                    ("outcome", w),
                    ("lower", lo),
                    ("upper", hi),
                    ("nodes", n),
                ]:
                    row[k + "_" + str(depth)] = a
            if row["remaining"]:
                row["tail"], _, row["tail_upper"], _ = certify(
                    g, b, c[later:], t[later:], depth=14
                )
            if row["outcome_11"] == "witness" or row["outcome_20"] == "witness":
                raise ValueError("positive proof contradicted")
            rows.append(row)
    assert {r["uid"] for r in rows} == labels
    write(TARGET / "released.csv", rows)


def summarize():
    before = read(OUT / "portable/start/checks.csv")
    initial = {r["uid"]: r["status"] for r in before if r["front"] == "repair"}
    assert len(initial) == 3050 and all(
        x in ("verified", "interior", "knot") for x in initial.values()
    )
    review(initial)
    summaries = []
    effects = []
    crosses = []
    for tag in PROCEDURES:
        arms = group(read(OUT / (tag + ".csv")), "method")
        converted = {}
        for (method,), rows in arms.items():
            assert {r["uid"] for r in rows} == set(initial) and len(rows) == len(
                initial
            )
            s = []
            for r in rows:
                delta = int(r["success"]) * int(initial[r["uid"]] != "verified")
                s.append(dict(r, success=delta))
                crosses.append(
                    dict(
                        tag=tag,
                        method=method,
                        uid=r["uid"],
                        initial=initial[r["uid"]],
                        passed=r["success"],
                        remedied=delta,
                        reason=r["reason"],
                        grid_reason=r.get("grid_reason", ""),
                    )
                )
            converted[method] = s
            for label, entries in [("all", rows)] + [
                (k[0], v) for k, v in group(rows, "dataset").items()
            ]:
                out = dict(
                    tag=tag,
                    method=method,
                    dataset=label,
                    n=len(entries),
                    accepted=sum(int(r["success"]) for r in entries),
                )
                for key in ["interior", "knot", "verified"]:
                    part = [r for r in entries if initial[r["uid"]] == key]
                    out[key] = len(part)
                    out["ok_" + key] = sum(int(r["success"]) for r in part)
                out["remedied"] = out["ok_interior"] + out["ok_knot"]
                assert out["accepted"] == out["remedied"] + out["ok_verified"]
                out["share"] = out["remedied"] / len(entries)
                summaries.append(out)
        a = "gate_joint" if "gate_joint" in converted else "gate"
        family = []
        for k, v in sorted(converted.items()):
            if k != a:
                family.append(dict(tag=tag, **paired(converted[a], v, seed=SEED)))
        holm(family)
        effects.extend(family)
    write(TARGET / "summary.csv", summaries)
    write(TARGET / "paired.csv", effects)
    write(TARGET / "rows.csv", crosses)
    dump(
        TARGET / "settings.json",
        dict(
            version="11.165",
            definition="All 3050 launches retained. The only positive event is a verified violation on the initial trajectory followed by a strict verified output within the measured budget.",
            selection="Frozen 35 ms historical cohorts. Same-clock effect sizes. No changed output, timing, hyperparameter or rank order.",
            seed=SEED,
            before=sha(OUT / "portable/start/checks.csv"),
            tables={k: sha(OUT / (k + ".csv")) for k in PROCEDURES},
        ),
    )
    print("before", Counter(initial.values()), "records", len(crosses))
    for r in summaries:
        if r["method"] == "gate_joint" and r["dataset"] == "all":
            print(r)


if __name__ == "__main__":
    summarize()
