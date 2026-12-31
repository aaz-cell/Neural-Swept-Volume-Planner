"""Separate necessary endpoint checks and impossible connectivity on IPA.

These outer volumes are exclusively negative evidence, never a success test.
"""

import json, hashlib, os, sys, pickle
from pathlib import Path
from collections import Counter
from time import perf_counter
import numpy as np
import fringe11
from protocol import OUT, SAFE, Grid, partition, group, write, read, parallel
from ipa11 import register, white, grid, grid_hash, path, ROOT, S, frozen, draw

C = json.loads(Path(__file__).with_suffix(".json").read_text())


def test():
    register()
    rng = np.random.default_rng(S["seed"] + 2)
    checks = []
    for i in range(36):
        name = S["bodies"][i % 3]
        b = partition(name)[0]
        a = rng.random((38, 49)) >= rng.uniform(0, 0.013)
        g = grid(a)
        f, k = (1 + i % 4, 64 + (i % 2) * 32)
        u, ui = fringe11.build(g, b, f, k)
        v, vi = fringe11.sparse(g, b, f, k, 750000)
        assert np.array_equal(u, v) and np.array_equal(ui, vi)
        p = np.c_[rng.uniform([0, 0], g.size, (2, 2)), rng.uniform(-8, 8, 2)]
        a = fringe11.compare(g, b, p, u, (f, k))
        assert a == fringe11.classify(g, b, v, f, k, p)
        checks.append(dict(i=i, name=name, f=f, k=k, runs=len(v), status=a))
    write(ROOT / "outer_tests.csv", checks)
    print("dense==compressed", len(checks), sum(r["runs"] for r in checks))


def jobs():
    state = frozen()
    if state["tasks"] != C["manifest"]:
        raise ValueError("wrong manifest")
    return [
        (r["layout"], r["view"], name, r["grid"])
        for r in read(ROOT / "grids.csv")
        for name in S["bodies"]
    ]


def level(job):
    (key, view, name, sha), i = job
    f, k = C["outer"][i]
    cache = ROOT / "outer" / f"{key}_{view}_{name}_{f}_{k}.csv"
    if cache.exists():
        return read(cache)
    register()
    both = white(key)
    g = grid(both[view])
    if grid_hash(g) != sha:
        raise ValueError("unexpected map")
    b = partition(name)[0]
    tick = perf_counter()
    z, stats = fringe11.sparse(g, b, f, k, 150000000)
    elapsed = perf_counter() - tick
    digest = hashlib.sha256(memoryview(z)).hexdigest()
    rows = []
    inputs = pickle.loads(path(key, view, name).read_bytes())
    for (m, sc), t in zip(inputs, draw(key, both), strict=True):
        points = {"route": np.c_[g.world(np.array(t[1:3])), np.zeros(2)]}
        if sc is not None:
            points["window"] = sc[1][[0, -1]]
        for part, p in points.items():
            ds = g.distances(b, p)
            w = [fringe11.witness(g, b, q) for q in p]
            why = fringe11.classify(g, b, z, f, k, p)
            assert (why == "fixed") == any(x is not None for x in w)
            for x, d in zip(w, ds):
                if (x is not None and d >= SAFE + 1.0e-10) or (
                    x is None and d < SAFE - 2.0e-5
                ):
                    raise AssertionError((m, part, x, d))
            if part == "route":
                assert (m["front"] == "endpoint") == (ds.min() < SAFE)
            rows.append(
                dict(
                    uid=m["uid"],
                    f=f,
                    k=k,
                    runs=len(z),
                    seconds=elapsed,
                    digest=digest,
                    why=why,
                    start=ds[0],
                    end=ds[1],
                    start_witness=w[0],
                    end_witness=w[1],
                    pad=stats[0] / 2**26,
                    part=part,
                    **{
                        j: m[j]
                        for j in [
                            "layout",
                            "view",
                            "dataset",
                            "map",
                            "name",
                            "front",
                            "id",
                        ]
                    },
                )
            )
    write(cache, rows)
    print(
        key,
        view,
        name,
        f,
        k,
        len(z),
        round(elapsed, 3),
        Counter(x["why"] for x in rows),
        flush=True,
    )
    return read(cache)


def title(i):
    return ROOT / ("bounds_" + str(i) + ".csv")


def plan(i):
    state = frozen()
    todo = jobs()
    if i:
        needs = {
            (r["layout"], r["view"], r["name"])
            for r in read(ROOT / "evidence_0.csv")
            if r["status"] == "open"
        }
        todo = [j for j in todo if j[:3] in needs]
    result = parallel(
        level, [(j, i) for j in todo], min(5, int(os.getenv("WORKERS", "3")))
    )
    rows = [r for a in result for r in a]
    assert len(rows) == len(group(rows, "uid", "part"))
    if not i:
        assert len(rows) == state["n"] + state["cases"]["repair"]
    write(title(i), rows)
    print("outer", i, len(todo), len(rows), Counter(r["why"] for r in rows), flush=True)


def approved(part):
    tag = "ipa_" + part
    proofs = {
        (r["uid"], r["method"]): r for r in read(OUT / "dyadic_axial" / (tag + ".csv"))
    }
    kept = {}
    for r in read(OUT / (tag + ".csv")):
        if r["success"] == "0":
            continue
        exact = proofs.pop((r["uid"], r["method"]))
        assert (
            r["coef_sha"] == exact["coef_sha"]
            and exact["status"] == "ok"
            and float(r["lower"]) >= SAFE
            and float(r["audit_ms"]) > 0
        )
        kept.setdefault((r["uid"], part), r)
    assert not proofs
    return kept


def book(i):
    key = lambda r: (r["uid"], r["part"])
    passed = {**approved("window"), **approved("route")}
    top = {key(r): r for r in read(title(1))} if i else {}
    dst = []
    for r in read(title(0)):
        u = key(r)
        p = top.pop(u, None)
        if p is not None:
            assert all(
                r[f] == p[f]
                for f in (
                    "start",
                    "end",
                    "start_witness",
                    "end_witness",
                    "front",
                    "name",
                    "layout",
                    "view",
                )
            )
            assert (r["why"] == "fixed") == (p["why"] == "fixed")
        reasons = {r["why"], p["why"] if p is not None else ""}
        why = (
            "fixed"
            if "fixed" in reasons
            else "separated" if "separated" in reasons else "open"
        )
        src = passed.pop(u, None)
        if src is not None:
            assert why == "open", (r, src)
            why = "constructed"
        dst.append(
            dict(
                **r,
                finer=p["why"] if p else "",
                status=why,
                **(
                    {f: src[f] for f in ["method", "coef_sha", "record", "archive"]}
                    if src
                    else {}
                ),
            )
        )
    assert (
        not top
        and not passed
        and not any(r["status"] == "open" and i and not r["finer"] for r in dst)
    )
    write(ROOT / ("evidence_" + str(i) + ".csv"), dst)
    summary = []
    for part in ("window", "route"):
        rows = [r for r in dst if r["part"] == part and r["front"] != "endpoint"]
        for axis in ["all", "dataset", "view", "name", "front", "layout"]:
            for (name,), batch in (
                [(("all",), rows)] if axis == "all" else group(rows, axis).items()
            ):
                v = Counter(r["status"] for r in batch)
                summary.append(
                    dict(
                        part=part,
                        category=axis,
                        label=name,
                        n=len(batch),
                        upper=len(batch) - v["fixed"] - v["separated"],
                        **{
                            k: v[k]
                            for k in ("fixed", "separated", "open", "constructed")
                        },
                    )
                )
                if axis in ("all", "dataset"):
                    print(summary[-1], flush=True)
    write(OUT / "tables/ipa" / f"outer_{i}.csv", summary)


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        if cmd == "test":
            test()
        elif cmd in ("0", "1"):
            plan(int(cmd))
        elif cmd in ("book0", "book1"):
            book(int(cmd[-1]))
        else:
            raise ValueError(cmd)
