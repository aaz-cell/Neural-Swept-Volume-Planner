"""Join every IPA certificate to the raw index, independent of strategy selection."""

import sys, os, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, SAFE, read, write, group, parallel, sha, dump
from ipa11 import frozen, ROOT
from indoorproof11 import key, source, DEST
from laserbook11 import audit
from orient11 import folder as axes
from streamcut11 import dest as cuts

HERE = OUT / "tables/ipa"


def unique_index(rows):
    lookup = {key(r): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("non-unique evidence key")
    return lookup


def apply_extra(records, rows, stage):
    for x in rows:
        item = records[key(x)]
        if x.get("positive") == "1":
            if x["agreed"] != "1" or item["status"] not in ("open", "constructed"):
                raise ValueError(("incompatible positive", x, item))
            if item["status"] == "open":
                item.update(
                    status="constructed",
                    stage=stage,
                    **{
                        k: x[k]
                        for k in (
                            "method",
                            "coef_sha",
                            "source",
                            "record",
                            "archive",
                            "saved_sha",
                        )
                    },
                )
        elif x.get("separated") == "1":
            if item["status"] not in ("open", "separated"):
                raise ValueError(("contradictory component cut", x, item))
            ids = json.loads(x["labels"])
            if ids[0] == ids[1] and ids[0] >= 0:
                raise ValueError("same component")
            item.update(
                status="separated",
                stage=stage,
                **{
                    k: x[k]
                    for k in ("labels", "terminals", "f", "k", "runs", "peak", "margin")
                },
            )


def catalogue(extra=()):
    state = frozen()
    cases = read(ROOT / "tasks.csv")
    idx = unique_index(read(DEST / "evidence.csv"))
    expected = {(x["uid"], "route") for x in cases} | {
        (x["uid"], "window") for x in cases if x["front"] == "repair"
    }
    if len(cases) != state["n"] or set(idx) != expected:
        raise ValueError("lost task")
    for x in idx.values():
        if x["status"] == "constructed":
            if not x.get("source"):
                x.update(source="ipa_" + x["part"], stage="registered")
            else:
                x.update(stage="projection")
        else:
            x["stage"] = x["status"]
    apply_extra(idx, read(axes / "all.csv"), "axis")
    apply_extra(idx, read(cuts / "level_1.csv"), "stream")
    apply_extra(idx, read(cuts / "fine.csv"), "fine")
    for stage, rows in extra:
        apply_extra(idx, rows, stage)
    # An independent implementation may supply a witness under a different clock.
    # Never edit the initial or replica score when consolidating this catalogue.
    for r in read(OUT / "shellgraph_ipa_route.csv"):
        if int(r["success"]):
            item = idx[r["uid"], "route"]
            if item["status"] == "open":
                item.update(
                    status="constructed",
                    source="shellgraph_ipa_route",
                    stage="extra_clock",
                    **{k: r[k] for k in ["method", "record", "archive", "coef_sha"]},
                )
            if item["status"] != "constructed":
                raise ValueError(("new solution against exclusion", r))
    return idx


def review(job):
    identity, rows, suffix = job
    file = ROOT / ("reviews" + suffix) / ("_".join(identity) + ".csv")
    signed = lambda collection: sorted(
        (r["uid"], r["part"], r["coef_sha"]) for r in collection
    )
    if file.is_file():
        existing = read(file)
        if signed(existing) != signed(rows):
            raise ValueError(("incompatible review", identity))
        if all(
            int(x["agreed"]) == 1
            and float(x["lower"]) >= SAFE
            and sha(OUT / x["source"] / x["archive"]) == x["file_hash"]
            for x in existing
        ):
            return existing
    g, b, data = source(*identity)
    records = []
    for r in rows:
        u, part = key(r)
        sc, task, ep = data[u]
        digest = sha(OUT / r["source"] / r["archive"])
        if r.get("saved_sha") and digest != r["saved_sha"]:
            raise ValueError(("unexpected witness", r))
        info = audit(g, sc, b, ep, r)
        if not info["agreed"] or float(info["lower"]) < SAFE:
            raise ValueError(("failed rereview", r))
        records.append(
            dict(
                uid=u,
                part=part,
                source=r["source"],
                archive=r["archive"],
                coef_sha=r["coef_sha"],
                file_hash=digest,
                stage=r["stage"],
                **info,
            )
        )
    write(file, records)
    return records


def finish(extended=False):
    suffix = "_complete" if extended else ""
    if extended:
        add = read(ROOT / "detour/all.csv")
        baseline = unique_index(read(ROOT / "catalogue.csv"))
        todo = {
            k for k, v in baseline.items() if k[1] == "window" and v["status"] == "open"
        }
        if {key(x) for x in add} != todo:
            raise ValueError("different auxiliary scope")
        if any(
            {(x["rotate"], x["reverse"]) for x in add if key(x) == v}
            != {("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}
            for v in todo
        ):
            raise ValueError("incomplete traversal controls")
        idx = catalogue([("detour", add)])
        if baseline.keys() != idx.keys() or any(
            x["status"] != "open" and idx[k]["status"] != x["status"]
            for k, x in baseline.items()
        ):
            raise ValueError("baseline drift")
    else:
        idx = catalogue()
    granted = [x for x in idx.values() if x["status"] == "constructed"]
    assert all(x["front"] != "endpoint" for x in granted)
    tasks = [
        (a, b, suffix) for a, b in group(granted, "layout", "view", "name").items()
    ]
    reports = parallel(review, tasks, min(5, int(os.getenv("WORKERS", 3))))
    checked = unique_index([x for report in reports for x in report])
    if set(checked) != set(map(key, granted)):
        raise ValueError("reviews and trajectories differ")
    for r in granted:
        result = checked[key(r)]
        assert result["coef_sha"] == r["coef_sha"]
        r.update(
            min_lower=result["lower"], segments=result["n"], duration=result["duration"]
        )
    full = list(idx.values())
    write(ROOT / f"catalogue{suffix}.csv", full)
    write(HERE / f"audited_witnesses{suffix}.csv", list(checked.values()))
    summary = []
    for scope in ("window", "route"):
        sample = [x for x in full if x["part"] == scope and x["front"] != "endpoint"]
        for label in ("all", "dataset", "view", "layout", "map", "name", "front"):
            for (view,), batch in (
                [(("all",), sample)] if label == "all" else group(sample, label).items()
            ):
                z = Counter(x["status"] for x in batch)
                origins = Counter(x["stage"] for x in batch)
                row = dict(
                    part=scope,
                    stratum=label,
                    label=view,
                    n=len(batch),
                    upper=len(batch) - z["fixed"] - z["separated"],
                    **{k: z[k] for k in ("fixed", "separated", "open", "constructed")},
                    **{"source_" + k: num for k, num in origins.items()},
                )
                assert row["upper"] == row["constructed"] + row["open"]
                summary.append(row)
                if label in ("all", "dataset"):
                    print(row, flush=True)
    write(HERE / f"catalogue{suffix}.csv", summary)
    dump(
        HERE / f"facts{suffix}.json",
        dict(
            n=len(full),
            valid=len(checked),
            observed_min_bound=min(float(x["lower"]) for x in checked.values()),
            identifiers=sha(ROOT / "tasks.csv"),
            labels=sha(ROOT / f"catalogue{suffix}.csv"),
            replays=sha(HERE / f"audited_witnesses{suffix}.csv"),
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] not in [[], ["extended"]]:
        raise ValueError(sys.argv)
    finish(len(sys.argv) > 1)
