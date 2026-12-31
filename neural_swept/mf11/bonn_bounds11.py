"""A posteriori separation and fixed-state checks for the laser map cohort."""

from pathlib import Path
from collections import Counter
import json, sys, hashlib, os
import numpy as np
from time import perf_counter
from bonn11 import make_grid, data, shapes, S, ROOT, lock, grid_hash
from protocol import OUT, partition, SAFE, read, write, group, parallel
import fringe11

B = json.loads(Path(__file__).with_suffix(".json").read_text())


def level(job):
    key, name, f, k = job
    path = ROOT / "exclusion" / f"{key}_{name}_{f}_{k}.csv"
    if path.exists():
        return read(path)
    shapes()
    state = lock()
    if state["tasks"] != B["input"]:
        raise ValueError("unexpected tasks")
    g = make_grid(key)
    b = partition(name)[0]
    if (
        grid_hash(g) != state["grids"][key]
        or hashlib.sha256(b.tobytes()).hexdigest() != state["bodies"][name]
    ):
        raise ValueError("mismatched geometry")
    items, pairs = data(key, g, name)
    start = perf_counter()
    z, diag = fringe11.sparse(g, b, f, k, 150000000)
    seconds = perf_counter() - start
    digest = hashlib.sha256(memoryview(z)).hexdigest()
    result = []
    for (m, sc), (t, source) in zip(items, pairs, strict=True):
        query = {"route": np.c_[g.world(np.asarray(t[1:3])), np.zeros(2)]}
        if sc is not None:
            query["window"] = sc[1][[0, -1]]
        for part, p in query.items():
            d = g.distances(b, p)
            v = [fringe11.witness(g, b, q) for q in p]
            cls = fringe11.classify(g, b, z, f, k, p)
            for val, wit in zip(d, v):
                if (wit is not None and val >= SAFE + 1.0e-10) or (
                    wit is None and val < SAFE - 2.0e-5
                ):
                    raise AssertionError((key, name, m["uid"], part, val, wit))
            assert (cls == "fixed") == any(w is not None for w in v)
            if part == "route":
                assert (m["front"] == "endpoint") == (min(d) < SAFE)
            result.append(
                dict(
                    map=key,
                    name=name,
                    uid=m["uid"],
                    part=part,
                    front=m["front"],
                    reason=cls,
                    first=float(d[0]),
                    last=float(d[-1]),
                    start_witness=v[0],
                    end_witness=v[1],
                    seconds=seconds,
                    runs=len(z),
                    f=f,
                    k=k,
                    digest=digest,
                    pad=diag[0] / 2**26,
                )
            )
    write(path, result)
    print(
        key,
        name,
        f,
        k,
        len(z),
        round(seconds, 3),
        Counter((q["part"], q["reason"]) for q in result),
        flush=True,
    )
    return read(path)


def measure(indices):
    tasks = [
        (key, name, *Slevel)
        for Slevel in [B["levels"][j] for j in indices]
        for key in S["maps"]
        for name in S["footprints"]
    ]
    items = parallel(level, tasks, min(int(os.environ.get("WORKERS", 2)), 3))
    observations = [r for rows in items for r in rows]
    for i in indices:
        f, k = B["levels"][i]
        sub = [r for r in observations if int(r["f"]) == f and int(r["k"]) == k]
        assert (
            len(sub)
            == len(group(sub, "uid", "part"))
            == B["n"] + lock()["cases"]["repair"]
        )
        assert len({r["digest"] for r in sub}) == len(S["maps"]) * len(S["footprints"])
        write(ROOT / f"bounds_{i}.csv", sub)
        print(f, k, Counter((r["part"], r["reason"]) for r in sub), flush=True)


def relation(part, additional=()):
    methods = [f"bonn_{part}"] + list(additional)
    witnessed = {}
    for topic in methods:
        checks = {
            (x["uid"], x["method"]): x
            for x in read(OUT / "dyadic_axial" / (topic + ".csv"))
        }
        for r in read(OUT / (topic + ".csv")):
            if not int(r["success"]):
                continue
            c = checks.pop((r["uid"], r["method"]))
            assert c["coef_sha"] == r["coef_sha"] and c["status"] == "ok"
            assert (
                float(r["lower"]) >= SAFE
                and float(r["audit_ms"]) > 0
                and not int(r.get("wrong") or 0)
            )
            witnessed.setdefault(r["uid"], (topic, r))
        if checks:
            raise ValueError("unused certificates")
    return witnessed


def review(tag, add=()):
    studies = {
        part: relation(part, [s for s in add if s.endswith("_" + part)])
        for part in ("window", "route")
    }
    v = [read(ROOT / f"bounds_{i}.csv") for i in range(len(B["levels"]))]
    rows = []
    for (uid, part), comparisons in group(
        [r for table in v for r in table], "uid", "part"
    ).items():
        assert len(comparisons) == len(v)
        p, q = comparisons
        for field in [
            "name",
            "map",
            "front",
            "first",
            "last",
            "start_witness",
            "end_witness",
        ]:
            assert p[field] == q[field]
        reasons = {r["reason"] for r in comparisons}
        if "fixed" in reasons and len(reasons) > 1:
            raise ValueError("inconsistent endpoint evidence")
        r = dict(
            uid=uid,
            part=part,
            **{
                key: q[key]
                for key in [
                    "map",
                    "name",
                    "front",
                    "first",
                    "last",
                    "start_witness",
                    "end_witness",
                ]
            },
            coarse=p["reason"],
            fine=q["reason"],
        )
        outcome = (
            "fixed"
            if "fixed" in reasons
            else "separated" if "separated" in reasons else "open"
        )
        template = studies[part].pop(uid, None)
        if template is not None:
            label, x = template
            if outcome != "open":
                raise AssertionError((r, template))
            outcome = "constructed"
            r.update(
                source=label,
                method=x["method"],
                coef_sha=x["coef_sha"],
                record=x["record"],
                archive=x["archive"],
            )
        r["outcome"] = outcome
        rows.append(r)
    assert not any(studies.values())
    write(ROOT / (tag + ".csv"), rows)
    summary = []
    for k in ("window", "route"):
        part = [x for x in rows if x["part"] == k and x["front"] != "endpoint"]
        for dimension in ["map", "name", "front", "all"]:
            for (key,), batch in (
                group(part, dimension).items()
                if dimension != "all"
                else [(("all",), part)]
            ):
                counts = Counter(x["outcome"] for x in batch)
                summary.append(
                    dict(
                        part=k,
                        split=dimension,
                        kind=key,
                        n=len(batch),
                        late=sum(r.get("source", None) in add for r in batch),
                        upper=len(batch) - counts["fixed"] - counts["separated"],
                        **{
                            z: counts[z]
                            for z in ("constructed", "open", "fixed", "separated")
                        },
                    )
                )
                if dimension == "all":
                    print(summary[-1], flush=True)
    write(OUT / "tables" / "bonn" / (tag + ".csv"), summary)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "classify":
            measure(range(len(B["levels"])))
        elif op == "book":
            review("online")
        elif op.isdigit():
            measure([int(op)])
        else:
            raise ValueError(op)
