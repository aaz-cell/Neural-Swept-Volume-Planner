"""Before/after accounting with all original launches. No adaptive policy."""

from collections import Counter
from pathlib import Path
import json
import numpy as np
from protocol import OUT, read, write, group, dump, sha

P = json.loads(Path(__file__).with_name("exposure11.json").read_text())
L = json.loads(Path(__file__).with_name("linkbook11.json").read_text())
ROOT = OUT / "tables/exposure"


def contrast(label, rows, noend, key):
    # Observational difference, not a randomized treatment. A map can have
    # no interior-only example. Never define a missing conditional rate as 0.
    cells = []
    for cluster, b in sorted(group(rows, "cluster").items()):
        sums = []
        for code in ("interior", "knot"):
            u = [
                r
                for r in b
                if r["status"] == code
                and not (noend and r["window"] in ("fixed", "fixed_endpoint"))
            ]
            sums.extend([len(u), sum(int(r[key]) for r in u)])
        cells.append(sums)
    z = np.array(cells)
    n = len(z)
    rng = np.random.default_rng(P["seed"])
    draws = rng.integers(n, size=(P["reps"], n))
    vals = z[draws].sum(axis=1)
    vals = vals[(vals[:, 0] > 0) & (vals[:, 2] > 0)]
    a, b, c, d = map(int, z.sum(axis=0))
    record = dict(
        cohort=label,
        scope="compatible_endpoints" if noend else "all",
        total=len(rows),
        metric=key,
        interior=a,
        knot=c,
        ok_interior=b,
        ok_knot=d,
        clusters=n,
        defined=len(vals),
    )
    if a and c:
        record["difference"] = b / a - d / c
        if n > 1 and len(vals):
            record["low"], record["high"] = np.percentile(
                vals[:, 1] / vals[:, 0] - vals[:, 3] / vals[:, 2], [2.5, 97.5]
            )
    return record


def run():
    tasks = read(OUT / "tables/linkbook/tasks.csv")
    original = {r["uid"]: r for r in read(OUT / "portable/start/checks.csv")}
    fresh = {r["file"] for r in read(OUT / "maps2/maps.csv") if not r["repeated"]}
    allrows = []
    summaries = []
    effects = []
    scores = []
    for (key,), items in group(tasks, "cohort").items():
        base = (
            original
            if key == "original"
            else {x["uid"]: x for x in read(ROOT / "full" / (key + ".csv"))}
        )
        rows = []
        for r in items:
            init = base[r["uid"]]
            assert init["body"] == r["body"] and init["status"] in (
                "knot",
                "interior",
                "unresolved",
                "verified",
            )
            if init["status"] == "verified":
                assert int(r["possible"]) == 1
            if r["window"] in ("fixed", "fixed_endpoint"):
                assert init["status"] == "knot"
            s = dict(
                r,
                status=init["status"],
                remedied=int(r["achieved"])
                * int(init["status"] in ("knot", "interior")),
            )
            rows.append(s)
        allrows += rows
        _, _, tag, method, _, _, n, _ = L["cohorts"][key]
        assert len(rows) == n
        arms = group(read(OUT / (tag + ".csv")), "method")
        targets = {key: rows}
        if key == "maps2":
            targets["fresh"] = [x for x in rows if x["map"] in fresh]
        for label, rr in targets.items():
            for current in ("all", "interior", "knot", "verified", "unresolved"):
                sub = (
                    rr
                    if current == "all"
                    else [x for x in rr if x["status"] == current]
                )
                base_record = dict(
                    cohort=label,
                    category=current,
                    n=len(sub),
                    maps=len(group(sub, "cluster")),
                )
                values = {
                    k: sum(int(x[k]) for x in sub)
                    for k in [
                        "achieved",
                        "possible",
                        "remedied",
                        "route_achieved",
                        "route_possible",
                    ]
                }
                values.update(
                    fixed=sum(x["window"] in ("fixed", "fixed_endpoint") for x in sub),
                    lost=sum(int(x["possible"]) - int(x["achieved"]) for x in sub),
                )
                summaries.append(dict(base_record, method=method, **values))
                condition = {s["uid"]: s["status"] for s in sub}
                for (k,), st in arms.items():
                    matches = [r for r in st if r["uid"] in condition]
                    assert len(matches) == len(sub)
                    ok = [r for r in matches if int(r["success"])]
                    passed = sum(
                        condition[t["uid"]] in ("knot", "interior") for t in ok
                    )
                    if k == method:
                        assert (
                            len(ok) == values["achieved"]
                            and passed == values["remedied"]
                        )
                    if not matches:
                        continue
                    report = dict(
                        base_record,
                        method=k,
                        achieved=len(ok),
                        remedied=passed,
                        ms=np.mean([float(v["ms"]) for v in matches]),
                        timeout=sum(v["reason"] == "timeout" for v in matches),
                    )
                    scores.append(report)
                if current == "all":
                    print(label, base_record, values)
            for metric in ("possible", "achieved"):
                for noend in (False, True):
                    effects.append(contrast(label, rr, noend, metric))
    assert len(allrows) == 7790 and len(set(x["uid"] for x in allrows)) == 7790
    write(ROOT / "joined.csv", allrows)
    write(ROOT / "summary.csv", summaries)
    write(ROOT / "effects.csv", effects)
    write(ROOT / "arms.csv", scores)
    dump(
        ROOT / "binding.json",
        dict(
            settings=P,
            source=sha(OUT / "tables/linkbook/tasks.csv"),
            scope=sha(ROOT / "joined.csv"),
        ),
    )


if __name__ == "__main__":
    run()
