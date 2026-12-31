"""Cross-check every physically identified MF10 publication against its certificate.
Positive paths exclude putative negative certificates only for the same query.
We never attribute an entire route to a certificate for its first repaired window.
"""

from collections import Counter
import csv, json, sys
from pathlib import Path


def rows(p):
    with p.open(newline="") as f:
        yield from csv.DictReader(f)


def scope(base, name):
    config = base / name / "paired.json"
    if config.exists():
        c = json.loads(config.read_text())
        if c["split"] in ("original", "dev"):
            return "route" if c["route"] else "window"
        return
    if name in {"dual_full", "dual_pilot", "dual_dev"}:
        return "window"
    prefix, _, suffix = name.rpartition("_")
    if suffix in ("dev", "original"):
        if prefix in ("joint", "allroute"):
            return "route"
        if prefix in ("clock", "cert", "parity"):
            return "window"
        if name != "raster_dev":
            raise ValueError(("label unknown", name))


def coherence(base, dest):
    labels = {
        "window": {
            r["uid"]: r["outcome"] == "feasible" for r in rows(base / "closure.csv")
        },
        "route": {
            r["uid"]: r["certificate"] == "verified"
            for r in rows(base / "bracket_audit.csv")
        },
    }
    if [(len(v), sum(v.values())) for v in labels.values()] != [
        (3050, 2645),
        (3295, 3123),
    ]:
        raise ValueError("reference populations")
    report = []
    seen = {k: set() for k in labels}
    for p in sorted((base / "dyadic_axial").glob("*.csv")):
        key = scope(base, p.stem)
        if not key:
            continue
        unique = set()
        n = 0
        for r in rows(p):
            u = r["uid"]
            if not labels[key].get(u):
                raise ValueError((p.stem, key, u))
            unique.add(u)
            n += 1
        report.append((p.stem, key, n, len(unique)))
        seen[key].update(unique)
    if not report:
        raise ValueError("no claims checked")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "scope", "rows", "distinct_uid"])
        w.writerows(report)
    print(
        Counter(x[1] for x in report),
        sum(x[2] for x in report),
        {k: len(v) for k, v in seen.items()},
    )


if __name__ == "__main__":
    coherence(Path(sys.argv[1]), Path(sys.argv[2]))
