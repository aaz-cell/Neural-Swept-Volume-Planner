"""Post-run cross-check. The policy must never read these retrospective labels.

Build one row per original MF10 input, including invalid endpoints and direct
paths. The separate route protocols have different clocks and their own columns.
Also bound *stopping only* under a fixed trace, independently for each cost.
"""

import csv
from collections import Counter
import itertools
import json
import math

from headroom11 import bounds, estimate
import numpy as np

from protocol import OUT, dump, read, sha, write
from verify_book11 import require, integer, mapping


def single(name, expected):
    rows = read(OUT / name)
    result = {r["uid"]: r for r in rows}
    require(len(result) == len(rows) and set(result) == expected, name, "id mismatch")
    return result


def check_release(row, label, budget):
    flag = integer(row, "success")
    require(flag in (0, 1), label, "invalid boolean")
    if flag:
        require(
            not integer(row, "wrong") and 0 <= float(row["ms"]) <= budget,
            label,
            "deadline or independent audit",
        )
        require(
            row.get("record")
            and len(row.get("coef_sha", "")) == 64
            and integer(row, "integer_code") == 1
            and float(row["lower"]) >= 0.09,
            label,
            "proof",
        )
    else:
        require(
            not row.get("record") and not row.get("coef_sha"),
            label,
            "unverified output",
        )
    return flag


def index():
    rows = read(OUT / "frozen.csv")
    require(len(mapping(rows, "uid")) == 3850, "MF10")
    valid = {r["uid"] for r in rows if r["front"] != "endpoint"}
    repair = {r["uid"] for r in rows if r["front"] == "repair"}
    require((len(valid), len(repair)) == (3295, 3050), "fixed scope")
    route = single("bracket_audit.csv", valid)
    local = single("closure.csv", repair)
    start = single("portable/start/checks.csv", valid)
    trials = {}
    for tag, methods, ids, budget in [
        (
            "jointcover_original",
            (
                "B2_joint",
                "B3_joint",
                "B5_joint",
                "C0_joint",
                "C5_joint",
                "C6_joint",
                "base_joint",
                "gate_joint",
                "refine_wide_joint",
            ),
            repair,
            35,
        ),
        ("allroute_original", ("locked", "expand"), valid, 500),
        ("boundroute_original", ("multi",), valid, 500),
        ("wave_original", ("bucket",), valid, 500),
    ]:
        data = [v for v in read(OUT / (tag + ".csv")) if v.get("front") != "endpoint"]
        proofs = mapping(read(OUT / "dyadic_axial" / (tag + ".csv")), "method", "uid")
        totals = mapping(
            read(OUT / "tables" / tag / "summary.csv"), "dataset", "method"
        )
        for m in methods:
            subset = [v for v in data if v["method"] == m]
            got = {v["uid"]: v for v in subset}
            require(set(got) == ids and len(got) == len(subset), tag, m, "unpaired")
            for v in subset:
                proof = proofs.get((m, v["uid"]))
                require(
                    bool(proof) == bool(integer(v, "success")),
                    tag,
                    m,
                    v["uid"],
                    "proof mismatch",
                )
                if proof:
                    require(
                        proof["status"] == "ok"
                        and integer(proof, "code") == 1
                        and all(
                            v[k] == proof[k] for k in ("archive", "record", "coef_sha")
                        ),
                        tag,
                        m,
                        "hash",
                    )
                    if tag == "allroute_original":
                        # This early experiment added integer replay outside its clock.
                        v.setdefault("integer_code", proof["code"])
            count = sum(check_release(v, (tag, m, v["uid"]), budget) for v in subset)
            require(count == integer(totals["all", m], "ok"), m, "summary mismatch")
            trials[m] = got
    out = []
    for r in rows:
        key = r["uid"]
        d = {
            k: r[k]
            for k in ("uid", "dataset", "map", "id", "name", "front", "init_sha", "dev")
        }
        if key in valid:
            d["initial"] = start[key]["status"]
            d["route_evidence"] = route[key]["certificate"]
            require(d["initial"] in ("knot", "interior", "verified"), key, "input")
        if key in repair:
            d["window_evidence"] = local[key]["outcome"]
        for m, by_id in trials.items():
            if key not in by_id:
                continue
            v = by_id[key]
            for k in ("success", "reason", "ms"):
                d[m + "_" + k] = v[k]
            if m in ("gate_joint", "bucket", "expand", "multi"):
                for k in ("record", "archive", "coef_sha", "lower", "audit_ms"):
                    d[m + "_" + k] = v.get(k, "")
            if integer(v, "success"):
                require(
                    (
                        d["route_evidence"] == "verified"
                        if m in ("bucket", "expand", "multi", "locked")
                        else d["window_evidence"] == "feasible"
                    ),
                    m,
                    key,
                    "contradictory evidence",
                )
        if key in repair:
            d["remedied"] = int(
                integer(d, "gate_joint_success")
                and d["initial"] in ("knot", "interior")
            )
        out.append(d)
    return out


def flags(meta):
    # Read only affected input files, checking the hashes saved by verify_book.
    log = []
    for item in read(OUT / "tables/book.csv"):
        tag = item["tag"]
        n = integer(item, "rejections_flagged")
        if not n:
            continue
        p = OUT / (tag + ".csv")
        require(sha(p) == item["sha"], p, "changed")
        first = len(log)
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if not integer(r, "wrong"):
                    continue
                require(check_release(r, tag, 0) == 0, tag, "released flag")
                log.append(
                    dict(
                        tag=tag,
                        **{
                            k: r.get(k, "")
                            for k in (
                                "uid",
                                "method",
                                "wrong",
                                "reason",
                                "ms",
                                "success",
                                "record",
                                "coef_sha",
                                "integer_code",
                                "replay_code",
                            )
                        }
                    )
                )
        require(len(log) - first == n, tag, "flag count")
    require(len(log) == meta["rejected_flags"], "book changed")
    return log


def test():
    # This check is independent of the greedy top-cost argument.
    trials = 0
    for n in range(1, 6):
        costs = np.asarray([3.0, 0.0, 5.0, 1.0, 2.0][:n])
        sets = list(itertools.product([False, True], repeat=n))
        for truth in sets:
            ok = np.array(truth)
            for k in range(n + 1):
                want = (
                    max(costs[list(mask)].sum() for mask in sets if sum(ok & mask) <= k)
                    / costs.sum()
                )
                require(math.isclose(estimate(costs, ok, k), want), n, k)
                trials += 1
    for invalid in (
        {"success": "1", "wrong": "1", "ms": "2"},
        {"success": "0", "record": "bad"},
        {"success": "1", "ms": "35.0001"},
        {"success": "-1"},
        {
            "success": "1",
            "record": "abc",
            "coef_sha": "a" * 64,
            "ms": "1",
            "integer_code": "1",
            "lower": "0.08999999999",
        },
    ):
        try:
            check_release(invalid, "mutation", 35)
        except ValueError:
            continue
        raise AssertionError(invalid)
    return trials


def run():
    tests = test()
    base = OUT / "tables"
    meta = json.loads((base / "book.json").read_text())
    main = index()
    warnings = flags(meta)
    limits = [
        v
        for t, m in [
            ("oneclock_original", "gate"),
            ("jointcover_original", "gate_joint"),
            ("jointcover_even4", "gate_joint"),
            ("jointcover_original", "refine_wide_joint"),
            ("jointcover_even4", "refine_wide_joint"),
        ]
        for v in bounds(t, m)
    ]
    write(base / "task_index.csv", main)
    if warnings:
        write(base / "refusals.csv", warnings)
    else:
        (base / "refusals.csv").write_text(
            "tag,uid,method,wrong,reason,ms,success,record,coef_sha,integer_code,replay_code\n"
        )
    write(base / "stop_limits.csv", limits)
    record = dict(
        raw=len(main),
        valid=sum("route_evidence" in d for d in main),
        window=sum("window_evidence" in d for d in main),
        approved=sum(integer(r, "gate_joint_success") for r in main),
        remedied=sum(integer(r, "remedied") for r in main),
        methods=[
            "jointcover_original",
            "allroute_original",
            "boundroute_original",
            "wave_original",
        ],
        flags=dict(Counter(x["reason"] for x in warnings)),
        flagged_uids=len(set(x["uid"] for x in warnings)),
        subset_tests=tests,
        files={
            f: sha(base / f)
            for f in ("book.csv", "task_index.csv", "stop_limits.csv", "refusals.csv")
        },
    )
    dump(base / "outcomes.json", record)
    print(record)
    for v in limits:
        if v["metric"] == "ms":
            print(v["tag"], v["method"], v["zero_loss"], v["extreme"])


if __name__ == "__main__":
    run()
