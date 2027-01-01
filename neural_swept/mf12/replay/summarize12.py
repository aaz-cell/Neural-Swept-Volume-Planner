"""Match every rerun to frozen MF11 by UID. Never feed evidence into planning."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from replay12 import OUT, SAFE, read
from protocol import write, group, sha, dump
from test_jointcover11 import replay
import numpy as np


def table(key, rows, solver):
    success = [r for r in rows if r["success"] == "1"]
    timing = np.array([float(r["ms"]) for r in rows])
    strict = [r for r in rows if solver != "bucket" and r["initial"] in ("knot", "interior")]
    fixed = [r for r in rows if r["window_evidence"] == "feasible"]
    return dict(
        dataset=key, n=len(rows), success=len(success), rate=len(success) / len(rows),
        witnessed_count=(len(strict) if solver != "bucket" else None),
        witnessed_repaired=(sum(int(r["success"]) for r in strict) if solver != "bucket" else None),
        witnessed_rate=(np.mean([int(r["success"]) for r in strict]) if strict else None),
        known_feasible_n=(len(fixed) if solver != "bucket" else None),
        known_feasible_ok=(sum(int(r["success"]) for r in fixed) if solver != "bucket" else None),
        mean_ms=timing.mean(), p50_ms=np.median(timing),
        p90_ms=np.percentile(timing, 90), p95_ms=np.percentile(timing, 95),
        p99_ms=np.percentile(timing, 99), max_ms=timing.max(),
        audit_extra_all_ms=np.mean([float(r["audit_ms"]) for r in rows]),
        audit_extra_ok_ms=np.mean([float(r["audit_ms"]) for r in success]) if success else None,
        timeout=sum(r["reason"] == "timeout" for r in rows),
        wrong=sum(int(r["wrong"]) for r in rows),
        reference_success=sum(int(r[solver + "_success"]) for r in rows),
        rescued=sum(r["change"] == "gained" for r in rows),
        lost=sum(r["change"] == "lost" for r in rows),
        different_accepted_curve=sum(r["change"] == "curve" for r in rows),
        accepted_min_lower=min([float(r["lower"]) for r in success], default=None),
    )


def report(split, solver, recheck=True):
    tag = solver + "_" + split
    route = solver == "bucket"
    path = OUT / (tag + ".csv")
    rows = read(path)
    ref = Path("results/mf11/tables/task_index.csv")
    old = {r["uid"]: r for r in read(ref) if split == "original" or r["dev"] == "1"}
    dst = OUT / "tables" / tag
    files = [ref, path, OUT / tag / "paired.json"]
    key = solver + "_"
    if route:
        if set(old) != {r["uid"] for r in rows} or len(rows) != len(old):
            raise ValueError("raw request mismatch")
        for r in rows:
            if r["front"] == "endpoint" and (r["success"] != "0" or r["reason"] != "endpoint"):
                raise ValueError(f"invalid endpoint accepted: {r['uid']}")
        rows = [r for r in rows if r["front"] != "endpoint"]
        old = {u: r for u, r in old.items() if r["front"] != "endpoint"}
        expected = {"original": 3295, "dev": 361}[split]
        separate = {}
    else:
        old = {u: r for u, r in old.items() if r["front"] == "repair"}
        expected = {"original": 3050, "dev": 327}[split]
        if recheck:
            replay(split, tag, {solver})
        separate = {r["uid"]: r for r in read(dst / "separate_veto.csv")}
        files.append(dst / "separate_veto.csv")
    if len(old) != expected or len(rows) != expected:
        raise ValueError("population mismatch")
    # The task index stores base_joint labels but its coefficient digests
    # live only in the original per-trial CSV.
    if solver == "base_joint":
        src = Path("results/mf11/jointcover_original.csv")
        files.append(src)
        with src.open() as f:
            for r in csv.DictReader(f):
                if r["method"] == solver and r["uid"] in old:
                    old[r["uid"]][key + "coef_sha"] = r["coef_sha"]
    paired = []
    evidence = "route_evidence" if route else "window_evidence"
    for r in rows:
        h = old.pop(r["uid"])
        if r["method"] != solver or any(r[k] != h[k] for k in ("dataset", "map", "name", "front")):
            raise ValueError(r["uid"])
        if int(r["success"]):
            if not (0 < float(r["ms"]) <= (500.0 if route else 35.0)
                    and float(r["lower"]) >= SAFE and r["integer_code"] == "1"
                    and r["wrong"] == "0" and float(r["audit_ms"]) > 0
                    and h[evidence] == ("verified" if route else "feasible")):
                raise ValueError(f"proof mismatch: {r['uid']}")
            if not route:
                v = separate.pop(r["uid"])
                if not (v["verified"] == "ok" and v["coef_sha"] == r["coef_sha"]
                        and r["replay_code"] == r["extra_why"] == r["veto_code"] == "ok"):
                    raise ValueError(f"veto mismatch: {r['uid']}")
        elif r["coef_sha"] or r["record"]:
            raise ValueError(f"refusal emitted a plan: {r['uid']}")
        cols = ["window_evidence", "route_evidence", "initial", key + "success",
                key + "reason", key + "coef_sha", "init_sha"]
        r.update({k: h[k] for k in cols})
        delta = int(r["success"]) - int(r[key + "success"])
        if delta:
            r["change"] = "gained" if delta == 1 else "lost"
        elif int(r["success"]):
            r["change"] = "curve" if r["coef_sha"] != r[key + "coef_sha"] else "identical"
        else:
            r["change"] = "both_fail"
        paired.append({k: r[k] for k in [
            "uid", "name", "dataset", "map", "front", "success", "reason",
            "ms", "audit_ms", "coef_sha", "change", *cols,
        ]})
    if old or separate:
        raise ValueError("unmatched data")
    write(dst / "paired_frozen.csv", paired)
    stats = [table("all", rows, solver)] + [
        table(k[0], subset, solver) for k, subset in sorted(group(rows, "dataset").items())
    ]
    write(dst / "summary.csv", stats)
    counts = Counter((r["dataset"], r[evidence], r["reason"]) for r in rows)
    write(dst / "evidence.csv", [dict(dataset=d, evidence=e, reason=k, count=v)
                               for (d, e, k), v in sorted(counts.items())])
    files += [dst / k for k in ("paired_frozen.csv", "summary.csv", "evidence.csv")]
    dump(dst / "sha256.json", {str(f): sha(f) for f in files})
    print((dst / "summary.csv").read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["original", "dev"])
    cli.add_argument("--solver", choices=["base_joint", "gate_joint", "bucket"], default="gate_joint")
    cli.add_argument("--reuse-audit", action="store_true")
    args = cli.parse_args()
    report(args.split, args.solver, not args.reuse_audit)
