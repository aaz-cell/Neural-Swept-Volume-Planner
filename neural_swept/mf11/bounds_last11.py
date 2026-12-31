"""Post-trial diagnostics only. Costs and witnesses never enter online selection."""

from collections import Counter
from pathlib import Path
from protocol import OUT, SAFE, sha, write, read, dump, group, atomic, partition
import sys, hashlib, numpy as np
from stats11 import TABLES, arr, load
from headroom11 import bounds


def map2_cover():
    import maps2
    from outer_int11 import IntegerCover, witness, interior

    maps2.shapes()
    covers = {}
    for name in maps2.spec["names"]:
        marker = (0.0, -0.12) if name == "hook11" else None
        covers[name] = IntegerCover(name, 48, 256, marker)
        c = covers[name]
        assert interior(partition(name)[0], c.marker)
        dump(
            OUT / "maps2" / ("outer_" + name + ".json"),
            dict(
                f=c.f,
                k=c.k,
                marker=c.marker.tolist(),
                details=c.meta.tolist(),
                sha=hashlib.sha256(c.masks.tobytes()).hexdigest(),
            ),
        )
        atomic(OUT / "maps2" / ("outer_" + name + ".bin"), c.masks.tobytes())
    book = []
    for (i, g, cases), (_, gm, paths) in zip(
        maps2.stream(), maps2.stream(True), strict=True
    ):
        dest = OUT / "maps2" / "bounds" / f"{i}.csv"
        if dest.exists():
            trial = read(dest)
            assert set(r["uid"] for r in trial) == set(r["uid"] for r, t in cases)
            book += trial
            continue
        assert np.array_equal(g.a, gm.a) and g.r == 1 and not g.discs
        trial = []
        for name, c in covers.items():
            body = partition(name)[0]
            component, info = c.solve(g)
            for (m, sc), (p, t) in zip(cases, paths, strict=True):
                assert m == p
                if p["name"] != name:
                    continue
                meta = dict(
                    uid=m["uid"],
                    map=m["map"],
                    front=m["front"],
                    name=name,
                    dataset=m["dataset"],
                    fresh=int(not m["repeated"]),
                    components=info[0],
                    nodes=info[1],
                    links=info[2],
                )
                endpoints = {"route": np.c_[g.world(np.asarray(t[1:3])), np.zeros(2)]}
                if sc is not None:
                    endpoints["window"] = sc[1][[0, -1]]
                for part, q in endpoints.items():
                    labels = [witness(g, body, a) for a in q]
                    state = "unknown"
                    if labels != [None, None]:
                        state = "fixed"
                    else:
                        for a in q:
                            c.validate_index(a)
                        u, v = component(q)
                        meta[part + "_a"] = u
                        meta[part + "_b"] = v
                        if u != v:
                            state = "separated"
                    meta[part] = state
                    meta[part + "_first"] = labels[0]
                    meta[part + "_last"] = labels[1]
                trial.append(meta)
        write(dest, trial)
        print(i, len(trial), flush=True)
        book += trial
    write(OUT / "exclusions_maps2.csv", book)


def map2_report():
    v = read(OUT / "exclusions_maps2.csv")
    assert (
        len(v) == len({r["uid"] for r in v}) == len(read(OUT / "maps2" / "tasks.csv"))
    )
    out = []
    for part, main in [("route", "bucket"), ("window", "gate")]:
        data = load(["maps2_" + part])
        lookup = {r["uid"]: r for r in v if r.get(part) and r["front"] != "endpoint"}
        for (uid,), obs in group(data, "uid").items():
            r = lookup.pop(uid)
            approved = [t for t in obs if int(t["success"])]
            winner = next(t for t in obs if t["method"] == main)
            state = r[part]
            if approved:
                assert state == "unknown" and all(t["coef_sha"] for t in approved)
                state = "constructed"
            out.append(
                dict(
                    uid=uid,
                    kind=part,
                    name=r["name"],
                    map=r["map"],
                    dataset=r["dataset"],
                    fresh=r["fresh"],
                    front=r["front"],
                    result=winner["reason"],
                    success=winner["success"],
                    state=state,
                    holder=approved[0]["method"] if approved else "",
                    example_sha=approved[0]["coef_sha"] if approved else "",
                )
            )
        assert not lookup
    write(TABLES / "maps2_book.csv", out)
    rows = []
    for (fresh, kind), data in group(out, "fresh", "kind").items():
        for ds, obs in [("all", data)] + [
            (k[0], v) for k, v in group(data, "dataset").items()
        ]:
            r = dict(
                fresh=fresh,
                kind=kind,
                dataset=ds,
                n=len(obs),
                primary=sum(int(x["success"]) for x in obs),
                **Counter(x["state"] for x in obs),
            )
            rows.append(r)
            if ds == "all":
                print(r)
    write(TABLES / "maps2_bounds.csv", rows)


def decompose():
    raw = {
        "window": {r["uid"]: r["outcome"] for r in read(OUT / "closure.csv")},
        "route": {r["uid"]: r["certificate"] for r in read(OUT / "bracket_audit.csv")},
    }
    scans = {
        tag: {
            r["uid"]: r["outcome"]
            for r in read(OUT / "scan_book.csv")
            if r["kind"] == key and r["front"] != "endpoint"
        }
        for tag, key in [("window", "local"), ("route", "route")]
    }
    rates = []
    missing = []
    protocols = [
        ("parity_original", "window"),
        ("common_original", "window"),
        ("oneclock_original", "window"),
        ("together_original", "window"),
        ("wave_original", "route"),
        ("boundroute_original", "route"),
        ("allroute_original", "route"),
        ("flat_ros2", "window"),
        ("oneclock_ros2", "window"),
        ("together_ros2", "window"),
    ]
    for tag, unit in protocols:
        truth = (raw if tag.endswith("_original") else scans)[unit]
        for (method,), rows in group(load([tag]), "method").items():
            assert (
                len(rows) == len(truth) and set(r["uid"] for r in rows) == truth.keys()
            )
            counts = Counter()
            for r in rows:
                possible = truth[r["uid"]] in ("constructed", "feasible", "verified")
                yes = int(r["success"])
                assert not yes or possible, (tag, method, r["uid"])
                counts[
                    ("ok" if yes else "unreached") if possible else truth[r["uid"]]
                ] += 1
                if possible and not yes:
                    counts["time_losses"] += int(r["reason"] == "timeout")
                    missing.append(
                        dict(
                            tag=tag,
                            method=method,
                            uid=r["uid"],
                            cause=r["reason"],
                            ms=r["ms"],
                        )
                    )
            rates.append(
                dict(
                    tag=tag,
                    unit=unit,
                    method=method,
                    n=len(rows),
                    max_gain=counts["unreached"] / len(rows),
                    **counts,
                )
            )
    write(TABLES / "residual_limits.csv", rates)
    write(TABLES / "residual_cases.csv", missing)
    costs = []
    for prefix in ("oneclock", "together"):
        for split in ("original", "sealed", "city", "ros2"):
            costs.extend(
                bounds(
                    prefix + "_" + split, "gate" if prefix == "oneclock" else "shared"
                )
            )
    write(TABLES / "cost_limits.csv", costs)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        {"cover": map2_cover, "maps2": map2_report, "decompose": decompose}[cmd]()
