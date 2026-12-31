"""Post-study evidence book. Verify every actual curve again.
Individual sources are selected only for offline feasibility bounds.
"""

import sys, time, os, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from protocol import OUT, SAFE, read, write, dump, sha, partition, group, parallel
from bonn11 import data, make_grid, grid_hash, lock, S, ROOT, shapes
from strand11 import verified
from closure11 import check
from dyadic11 import verify
from solid11 import Solid
from flow11 import limits
from route11 import full_audit


def ledger():
    inputs = read(ROOT / "combined_high.csv")
    rows = {(r["uid"], r["part"]): r for r in inputs}
    assert len(rows) == len(inputs) == 1135
    for r in rows.values():
        r["origin"] = r["outcome"]
    used = []

    def witness(row, part, label, folder, key="coef_sha"):
        u = row["uid"]
        v = rows[u, part]
        assert v["outcome"] in ["open", "constructed"]
        archive = folder / row["archive"]
        assert sha(archive) == row["sha"]
        if v["outcome"] == "open":
            v.update(
                source=str(folder.relative_to(OUT)),
                method=label,
                outcome="constructed",
                coef_sha=row[key],
                archive=row["archive"],
                record="",
            )
            used.append((u, label))

    for x in read(OUT / "yawcase.csv"):
        if int(x["positive"]):
            assert x["decision"] == "verified" and x["wrap"] == "0"
            witness(x, "window", "mixed_yaw", OUT / "yawcase", "hash")
    for x in read(OUT / "slit" / "pass.csv"):
        witness(x, "window", "manual_slit", OUT / "slit")
    for level in ("first", "next"):
        for x in read(OUT / ("strand_" + level + ".csv")):
            if int(x["success"]):
                witness(x, "route", "strand_" + level, OUT / "strand" / level)
    for x in read(OUT / "weave.csv"):
        if int(x["success"]):
            witness(
                x,
                "route",
                "weave_" + x["method"],
                OUT / "weave" / x["level"] / x["method"],
            )
    for z in read(OUT / "caliper/proofs.csv"):
        v = rows[z["uid"], "route"]
        if v["outcome"] not in ["open", "separated"]:
            raise AssertionError((z, v))
        v.update(
            outcome="moving_cut",
            method=z["method"],
            source="caliper/" + z["method"],
            archive=z["uid"] + ".json",
        )
    if any(r["outcome"] == "open" for r in rows.values()):
        raise ValueError(
            (
                "Unresolved cases, no closed book",
                [
                    (r["uid"], r["part"])
                    for r in rows.values()
                    if r["outcome"] == "open"
                ],
            )
        )
    print("Added sources", Counter(label for u, label in used), flush=True)
    return rows


def audit(g, sc, b, ep, r):
    token = r["record"] + "_" if r.get("record") else ""
    path = OUT / r["source"] / r["archive"]
    assert path.is_relative_to(OUT)
    with np.load(path, allow_pickle=False) as arr:
        c = arr[token + "c"]
        t = arr[token + "t"]
    assert c.dtype == t.dtype == np.float64 and c.shape == (len(t), 6, 3)
    digest = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
    if digest != r["coef_sha"]:
        raise ValueError(("wrong polynomial", r))
    if r["part"] == "window":
        ok, stats = check(g, sc, c, t)
        meta = dict(
            n=len(t),
            integer=stats["integer"],
            native=stats["native"],
            lower=stats["lower"],
            geos=stats.get("review"),
            dynamics=stats["dynamics"],
            duration=t.sum(),
            error=stats["join_error"],
            agreed=int(ok),
        )
    else:
        code, _, bounds, _ = Solid(b, g, gate=2).check(c, t, depth=18)
        dy = verify(g, b, c, t, limit=10000000)
        codes, _ = limits(c, t)
        status, res = full_audit(g, b, c, t, ep)
        ok = (
            code == 1
            and bounds[0] >= SAFE
            and (codes == 1).all()
            and dy["code"] == 1
            and status == "ok"
            and res["lower"] >= SAFE
        )
        meta = dict(
            n=len(t),
            integer=dy["status"],
            native=code,
            lower=bounds[0],
            geos=status,
            dynamics=int(min(codes)),
            duration=t.sum(),
            agreed=int(ok),
        )
    if not ok:
        raise AssertionError((r, meta))
    return meta


def for_map(job):
    key, name, part = job
    shapes()
    state = lock()
    g = make_grid(key)
    b = partition(name)[0]
    assert (
        state["grids"][key] == grid_hash(g)
        and state["bodies"][name] == hashlib.sha256(b.tobytes()).hexdigest()
    )
    tasks, pairs = data(key, g, name)
    work = {(a["uid"], a["part"]): a for a in part}
    directory = ROOT / "reviews"
    output = []
    for (m, sc), (task, _) in zip(tasks, pairs, strict=True):
        u = m["uid"]
        ep = np.c_[g.world(task[1:3]), np.zeros(2)]
        for kind in ("window", "route"):
            if kind == "window" and sc is None:
                continue
            r = work.pop((u, kind))
            if r["outcome"] == "constructed":
                saved = directory / (u + "_" + kind + ".csv")
                if not saved.exists():
                    tic = time.perf_counter()
                    v = audit(g, sc, b, ep, r)
                    write(
                        saved,
                        [
                            dict(
                                **v,
                                coef_sha=r["coef_sha"],
                                review_ms=1000 * (time.perf_counter() - tic)
                            )
                        ],
                    )
                (v,) = read(saved)
                assert v["coef_sha"] == r["coef_sha"] and v["agreed"] == "1"
                r.update(v)
            output.append(r)
    assert not work
    print(key, name, len(output), Counter(x["outcome"] for x in output), flush=True)
    return output


def run():
    rows = ledger()
    jobs = [(m, b, p) for (m, b), p in group(rows.values(), "map", "name").items()]
    result = [
        x
        for part in parallel(for_map, jobs, min(int(os.getenv("WORKERS", 1)), 5))
        for x in part
    ]
    assert len(result) == len(rows)
    write(ROOT / "closed.csv", result)
    t = []
    for part in ("window", "route"):
        pool = [r for r in result if r["part"] == part and r["front"] != "endpoint"]
        for dim in ("all", "name", "map"):
            for (name,), batch in (
                group(pool, dim).items() if dim != "all" else [(("all",), pool)]
            ):
                counts = Counter(x["outcome"] for x in batch)
                manual = sum(r.get("method") == "manual_slit" for r in batch)
                entry = dict(
                    part=part,
                    group=dim,
                    name=name,
                    total=len(batch),
                    manual=manual,
                    **{
                        k: counts[k]
                        for k in ["fixed", "separated", "moving_cut", "constructed"]
                    }
                )
                assert len(batch) == sum(
                    entry[k]
                    for k in ["fixed", "separated", "moving_cut", "constructed"]
                )
                t.append(entry)
                if dim == "all":
                    print(entry, flush=True)
    write(OUT / "tables/bonn/closed.csv", t)


def recheck():
    pending = group(
        [r for r in read(OUT / "weave.csv") if r["success"] == "1"], "map", "name"
    )
    checks = []
    for (key, name), subset in pending.items():
        shapes()
        g = make_grid(key)
        b = partition(name)[0]
        byid = group(subset, "uid")
        items, pairs = data(key, g, name)
        for (m, _), (task, _) in zip(items, pairs, strict=True):
            for r in byid.pop((m["uid"],), []):
                ep = np.c_[g.world(task[1:3]), np.zeros(2)]
                path = OUT / "weave" / r["level"] / r["method"] / r["archive"]
                assert sha(path) == r["sha"]
                with np.load(path, allow_pickle=False) as a:
                    c = a["c"]
                    t = a["t"]
                    p = a["path"]
                assert (
                    hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    == r["coef_sha"]
                )
                pair, stats = verified(g, b, ep, p)
                assert (
                    pair is not None
                    and np.array_equal(pair[0], c)
                    and np.array_equal(pair[1], t)
                )
                checks.append(
                    dict(
                        uid=m["uid"],
                        level=r["level"],
                        method=r["method"],
                        coef_sha=r["coef_sha"],
                        **stats
                    )
                )
        assert not byid
    write(OUT / "weave/replay.csv", checks)
    print("independent replay", len(checks), flush=True)


if __name__ == "__main__":
    recheck()
    run()
