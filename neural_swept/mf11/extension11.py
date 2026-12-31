"""Second laser cohort: apply the fixed projection recipe outside the timing table.
No handwritten waypoint, .128 construction, or choice by map number or body.
"""

from pathlib import Path
from collections import Counter
import time, json, os, sys, hashlib, io
import numpy as np
from protocol import OUT, partition, SAFE, read, write, group, atomic, parallel, sha
from laserhold11 import pairs, ROOT, register, make_grid, grid_hash, frozen, H
from solid11 import Solid
from quick11 import lookup
from closure11 import check
from lift11 import lift
from strand11 import path, improve
from weave11 import correct
from laserbook11 import audit
import fringe11

S = json.loads(Path(__file__).with_suffix(".json").read_text())
store = OUT / "extension"


def identity():
    state = frozen()
    assert state["tasks"] == S["manifest"]
    return state


def window():
    from joint_trial11 import compare

    st = identity()
    tag = "laserextra_window"
    compare(tag, "laserhold", {**S, "inputs": st}, st["cases"]["repair"])
    rows = read(OUT / (tag + ".csv"))
    if any(r["reason"] == "timeout" for r in rows):
        raise ValueError("watchdog exceeded")


def inputs(key, name):
    st = identity()
    register()
    g = make_grid(key)
    b = partition(name)[0]
    assert (
        grid_hash(g) == st["grids"][key]
        and hashlib.sha256(b.tobytes()).hexdigest() == st["profiles"][name]
    )
    items, queries = pairs(key, g, name)
    out = []
    for (m, sc), (task, _) in zip(items, queries, strict=True):
        out.append((m, sc, task, np.c_[g.world(task[1:3]), np.zeros(2)]))
    return g, b, out


def level(job):
    key, name = job
    f, k = S["outer"]
    output = store / "levels" / f"{key}_{name}.csv"
    if output.exists():
        return read(output)
    g, b, items = inputs(key, name)
    tic = time.perf_counter()
    z, diag = fringe11.sparse(g, b, f, k, 150000000)
    elapsed = time.perf_counter() - tic
    top = hashlib.sha256(memoryview(z)).hexdigest()
    out = []
    for m, sc, t, ep in items:
        tasks = {"route": ep}
        if sc is not None:
            tasks["window"] = sc[1][[0, -1]]
        for part, ends in tasks.items():
            u = m["uid"]
            cls = fringe11.classify(g, b, z, f, k, ends)
            e = [fringe11.witness(g, b, p) for p in ends]
            d = g.distances(b, ends)
            assert (cls == "fixed") == any(r is not None for r in e) == (min(d) < SAFE)
            if part == "route":
                assert (m["front"] == "endpoint") == (cls == "fixed")
            out.append(
                dict(
                    uid=u,
                    map=key,
                    name=name,
                    part=part,
                    original=cls,
                    front=m["front"],
                    f=f,
                    k=k,
                    first=d[0],
                    last=d[1],
                    start_witness=e[0],
                    end_witness=e[1],
                    runs=len(z),
                    sha_graph=top,
                    init_s=elapsed,
                )
            )
    print(
        key,
        name,
        len(out),
        Counter((r["part"], r["original"]) for r in out),
        flush=True,
    )
    write(output, out)
    return read(output)


def outer():
    jobs = [(m, n) for m in H["maps"] for n in H["bodies"]]
    rows = [
        r
        for chunk in parallel(level, jobs, min(4, int(os.getenv("WORKERS", 1))))
        for r in chunk
    ]
    assert (
        len(group(rows, "uid", "part"))
        == len(rows)
        == identity()["n"] + identity()["cases"]["repair"]
    )
    write(OUT / "extension_levels.csv", rows)


def eligible():
    labels = read(OUT / "extension_levels.csv")
    proofs = {}
    for part, labels0 in [
        ("window", ["laserhold_window", "laserextra_window"]),
        ("route", ["laserhold_route"]),
    ]:
        for tag in labels0:
            certs = {
                (r["uid"], r["method"]): r
                for r in read(OUT / "dyadic_axial" / (tag + ".csv"))
            }
            for x in read(OUT / (tag + ".csv")):
                if not int(x["success"]):
                    continue
                c = certs.pop((x["uid"], x["method"]))
                assert (
                    c["coef_sha"] == x["coef_sha"]
                    and c["status"] == "ok"
                    and float(x["lower"]) >= SAFE
                )
                proofs.setdefault(
                    (x["uid"], part),
                    dict(
                        source=tag,
                        method=x["method"],
                        record=x["record"],
                        coef_sha=x["coef_sha"],
                        archive=x["archive"],
                    ),
                )
            if certs:
                raise ValueError("unused proof")
    for r in labels:
        r["outcome"] = r["original"]
        entry = proofs.pop((r["uid"], r["part"]), None)
        if entry:
            assert r["outcome"] == "undetermined"
            r.update(entry, outcome="constructed")
    if proofs:
        raise ValueError("unknown labels")
    return labels


def bundle(g, b, sc, ep, z, source, mode, folder, arrays, trace=None):
    c = arrays["c"]
    t = arrays["t"]
    arc = folder / (z["uid"] + ".npz")
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic(arc, buf.getvalue())
    z.update(
        outcome="constructed",
        method=mode,
        source=str(folder.relative_to(OUT)),
        record="",
        archive=arc.name,
        coef_sha=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
        saved_sha=sha(arc),
        from_stage=source,
    )
    if trace is not None:
        write(folder / (z["uid"] + ".trace.csv"), trace)
    return audit(g, sc, b, ep, z)


def inspect(job):
    key, name, parts = job
    g, b, items = inputs(key, name)
    index = {(r["uid"], r["part"]): r for r in parts}
    h = store / "status"
    remaining = []
    rows = []

    def save(r):
        print(r["uid"], r["part"], r.get("method"), r["outcome"], flush=True)
        write(h / (r["uid"] + "_" + r["part"] + ".csv"), [r])
        rows.append(r)

    for m, sc, task, ep in items:
        uid = m["uid"]
        for part in ("route", "window"):
            if (uid, part) not in index:
                continue
            z = index.pop((uid, part))
            saved = h / (uid + "_" + part + ".csv")
            if saved.is_file():
                rows += read(saved)
                continue
            if z["outcome"] != "undetermined":
                if z["outcome"] == "constructed":
                    extra = audit(g, sc, b, ep, z)
                    z.update(extra)
                write(saved, [z])
                rows.append(z)
                continue
            if part == "route":
                remaining.append((z, task, ep))
                continue
            start = time.perf_counter()
            s = Solid(b, g, gate=2)
            for f, k in S["local"]:
                code, p, meta = lookup(
                    s, sc[1], f, k, 1, 1, S["cap"], limit=S["local_limit"]
                )
                z[f"code_{f}_{k}"] = code
                if p is None:
                    continue
                proposed = lift(p, sc[2])
                if proposed is None:
                    continue
                c, t = proposed
                ok, _ = check(g, sc, c, t)
                if ok:
                    z.update(
                        bundle(
                            g,
                            b,
                            sc,
                            ep,
                            z,
                            "yaw",
                            "yaw_" + str(k),
                            store / "windows",
                            dict(path=p, c=c, t=t),
                        )
                    )
                    break
            z["extra_s"] = time.perf_counter() - start
            save(z)
    if index:
        raise ValueError(index)
    for j, (f, k) in enumerate(S["seeds"]):
        if not remaining:
            break
        again = []
        tic = time.perf_counter()
        cover, diag = fringe11.sparse(g, b, f, k, 40000000)
        charge = time.perf_counter() - tic
        for r, task, ep in remaining:
            # Preserve all rejections as well as the last positive path.
            film = []
            r["seed_graph_s_" + str(j)] = charge
            tic = time.perf_counter()
            p, meta = path(g, b, task[1:3], f, k, cover)
            folder = store / ("graph" + str(j))
            r["nodes_" + str(j)] = meta["nodes"]
            if p is None:
                if fringe11.classify(g, b, cover, f, k, ep) == "separated":
                    r.update(outcome="separated", source="outer_" + str(j))
            else:
                meta, film, a = improve(g, b, ep, p)
                folder_file = folder / (r["uid"] + ".trace.csv")
                write(folder_file, film)
                state = "strand"
                trajectory = p
                if "c" not in a:
                    trajectory = a["failed"]
                    meta, log, a = correct(g, b, ep, trajectory, False)
                    write(folder / (r["uid"] + ".extra.csv"), log)
                    state = "weave"
                if "c" in a:
                    r.update(
                        bundle(
                            g,
                            b,
                            None,
                            ep,
                            r,
                            "extend_" + str(j),
                            state,
                            folder,
                            dict(seed=p, initial=trajectory, **a),
                        )
                    )
                else:
                    buf = io.BytesIO()
                    np.savez_compressed(
                        buf, seed=p, initial=trajectory, failed=a["failed"]
                    )
                    atomic(folder / (r["uid"] + ".failed.npz"), buf.getvalue())
            r["stage_s_" + str(j)] = time.perf_counter() - tic
            if r["outcome"] == "undetermined" and j + 1 < len(S["seeds"]):
                again.append((r, task, ep))
            else:
                save(r)
        remaining = again
    return rows


def study():
    jobs = [(m, b, v) for (m, b), v in group(eligible(), "map", "name").items()]
    final = [
        row
        for batch in parallel(inspect, jobs, min(4, int(os.getenv("WORKERS", 1))))
        for row in batch
    ]
    assert len(final) == len(group(final, "uid", "part")) == len(eligible())
    assert all(int(r["agreed"]) for r in final if r["outcome"] == "constructed")
    write(OUT / "extension.csv", final)
    table = []
    for part in ("window", "route"):
        v = [r for r in final if r["part"] == part and r["front"] != "endpoint"]
        for field in ("all", "name", "map"):
            for (key,), w in (
                group(v, field).items() if field != "all" else [(("all",), v)]
            ):
                count = Counter(z["outcome"] for z in w)
                entry = dict(
                    part=part,
                    dimension=field,
                    key=key,
                    n=len(w),
                    **{
                        k: count[k]
                        for k in ("fixed", "separated", "constructed", "undetermined")
                    },
                )
                table.append(entry)
                if field == "all":
                    print(entry, flush=True)
    write(OUT / "tables" / "laserhold" / "diagnostic.csv", table)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "window":
            window()
        elif op == "outer":
            outer()
        elif op == "diagnose":
            study()
        else:
            raise ValueError(op)
