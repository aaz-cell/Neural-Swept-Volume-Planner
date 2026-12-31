"""Join the isolated reconstructions to releases already verified against full solids."""

from collections import Counter
from pathlib import Path
import csv, gzip, io, json, runpy

HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "scope11.py"))
require, read = S["require"], S["readfile"]
T = json.loads((HERE / "after11.json").read_text())


def pair(o):
    src = o / "portable"
    past = gzip.decompress((src / "mf10_public.csv.gz").read_bytes())
    require(S["digest"](past) == T["history"], "wrong archived trial")
    rows = [
        r
        for r in csv.DictReader(io.StringIO(past.decode()))
        if r["method"] == "C6" and r["front"] == "repair"
    ]
    index = {".".join(r[k] for k in ("dataset", "map", "id")): r for r in rows}
    require(len(index) == len(rows) == 3050, "missing or repeated history tasks")
    before = read(src / "start/checks.csv")
    initial = {r["uid"]: r["status"] for r in before if r["front"] == "repair"}
    logical = {
        r["uid"]: r["window"]
        for r in read(src / "evidence/checks.csv")
        if r["front"] == "repair"
    }
    require(index.keys() == initial.keys() == logical.keys(), "incomplete launches")
    arm = {}
    for v in read(src / "full/checks.csv"):
        if "jointcover_original/gate_joint" in v["references"].split(","):
            require(
                v["status"] == "verified" and v["uid"] not in arm,
                "duplicate or unknown reconstruction",
            )
            arm[v["uid"]] = v["sha"]
    require(all(logical[k] == "plan" for k in arm), "inconsistent release or exclusion")
    data = read(src / "after/checks.csv")
    report = {r["uid"]: r for r in data}
    require(
        len(report) == len(data) == T["rows"]
        and set(report) == {k for k, r in index.items() if r["point_ok"] == "1"},
        "point records",
    )
    depth = read(src / "components/checks.csv")
    violations = {k for k, r in report.items() if r["legacy"] == "witness"}
    hist = {r["uid"]: r for r in depth}
    require(
        len(depth) == len(hist) == T["confirmed"] and set(hist) == violations,
        "solid failures",
    )
    out = []
    for uid, r in sorted(index.items()):
        z = report.get(uid)
        first = initial[uid]
        result = dict(
            uid=uid,
            before=first,
            old_success=int(r["success"]),
            disposition=r["reason"],
            scope=logical[uid],
            receipt=arm.get(uid, ""),
            delivered=int(uid in arm),
            remedied=int(uid in arm and first != "verified"),
            witness=int(uid in violations),
        )
        if z:
            require(
                z["legacy"] == r["grid_reason"]
                and not z["changed"]
                and z["point_resolved"] == "1",
                "failed point reconstruction",
            )
            result.update(post=z["status"], attempt=z["sha"])
            if uid in violations:
                d = hist[uid]
                require(
                    first != "verified"
                    and z["status"] in ("knot", "interior")
                    and z["sha"] == d["sha"]
                    and not int(z["knot_unknown"]),
                    "condition mismatch",
                )
                for mode in ("", "boundary_", "cells_"):
                    require(
                        d[mode + "state"] in ("clearance", "overlap", "above"),
                        "unresolved severity",
                    )
                require(d["state"] != "above", "threshold contradiction")
                result.update(
                    entities=d["cells_state"],
                    boundary=d["boundary_state"],
                    upper_um=d["upper_um"],
                )
            else:
                require(z["status"] == "verified", "missing admission proof")
        out.append(result)
    measures = {}
    for label, xs in [
        ("all", out),
        ("witness", [r for r in out if r["witness"]]),
        ("no_point_pass", [r for r in out if r["uid"] not in report]),
    ]:
        measures[label] = dict(
            n=len(xs),
            admitted=sum(r["delivered"] for r in xs),
            remedied=sum(r["remedied"] for r in xs),
            original=sum(r["old_success"] for r in xs),
            scope=Counter(r["scope"] for r in xs),
            transition=Counter(r["before"] + "/" + r.get("post", "-") for r in xs),
        )
    dst = src / "transition"
    S["writefile"](dst / "checks.csv", out)
    (dst / "summary.json").write_text(
        json.dumps(measures, sort_keys=True, indent=2) + "\n"
    )
    print("history", json.dumps(measures["witness"], sort_keys=True))
    return measures


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/mf11"))
    pair(p.parse_args().root)
