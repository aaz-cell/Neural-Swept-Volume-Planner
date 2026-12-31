"""From over-cover to trajectory, without promoting a connected cell to verified."""

import sys, hashlib, time, json, os, pickle
from collections import Counter
from pathlib import Path
import numpy as np
from protocol import OUT, read, write, group, parallel, sha, partition
from ipa11 import ROOT, register, grid, grid_hash, white, draw, frozen, path
from strand11 import path as wrapped, improve
from tether11 import chain
from weave11 import correct
from pulse11 import rest, stretch, split
from spliceproof11 import minimum, retime
from closure11 import check
from extension11 import bundle
from laserbook11 import audit
import fringe11

S = json.loads(Path(__file__).with_suffix(".json").read_text())
DEST = ROOT / "posterior"


def key(r):
    return (r["uid"], r["part"])


def source(layout, view, name):
    profiles = register()
    both = white(layout)
    g = grid(both[view])
    (a,) = [
        r
        for r in read(ROOT / "grids.csv")
        if (r["layout"], r["view"]) == (layout, view)
    ]
    assert grid_hash(g) == a["grid"]
    b = partition(name)[0]
    assert hashlib.sha256(b.tobytes()).hexdigest() == profiles[name]
    tasks = pickle.loads(path(layout, view, name).read_bytes())
    items = {}
    for (m, sc), t in zip(tasks, draw(layout, both), strict=True):
        assert m["id"] == t[0] and m["src"] == str(t[1]) and m["dst"] == str(t[2])
        ep = np.c_[g.world(np.array(t[1:3])), np.zeros(2)]
        items[m["uid"]] = (sc, t, ep)
    return g, b, items


def times(g, sc, p):
    raw = rest(p)
    period = sc[2]
    logs = []
    for law, dur, q in [
        ("smooth", minimum(p).sum(), retime(p, period)),
        ("pulse", raw[1].sum(), stretch(*raw, period)),
    ]:
        row = dict(
            law=law, duration=dur, allowed=period.sum(), reason="duration", verified=0
        )
        if q is None:
            logs.append(row)
            continue
        for n in S["slices"]:
            c, t = split(*q, n)
            ok, r = check(g, sc, c, t)
            logs.append(
                dict(
                    **{**row, "reason": "pass" if ok else "veto", "verified": int(ok)},
                    slices=n,
                    **{
                        k: r[k]
                        for k in (
                            "join_error",
                            "integer",
                            "lower",
                            "dynamics",
                            "native",
                            "review",
                        )
                        if k in r
                    },
                )
            )
            if ok:
                return logs, dict(c=c, t=t, path=p)
    return logs, None


def work(job):
    identity, batch, level = job
    folder = DEST / str(level)
    g, b, items = source(*identity)
    f, k = S["levels"][level]
    z = None
    saved = []
    for x in batch:
        uid, part = key(x)
        root = folder / part
        ck = root / (uid + ".csv")
        sc, t, ep = items[uid]
        if ck.exists():
            (r,) = read(ck)
            if int(r["positive"]):
                assert sha(OUT / r["source"] / r["archive"]) == r["saved_sha"]
                audit(g, sc, b, ep, r)
            saved.append(r)
            continue
        if z is None:
            tic = time.perf_counter()
            z, _ = fringe11.sparse(g, b, f, k, 150000000)
            build = time.perf_counter() - tic
            digest = hashlib.sha256(memoryview(z)).hexdigest()
            if digest != x["graph"]:
                raise AssertionError("different necessary-condition graph")
        assert digest == x["graph"]
        rec = dict(
            uid=uid,
            part=part,
            layout=identity[0],
            view=identity[1],
            name=identity[2],
            f=f,
            k=k,
            level=level,
            graph=digest,
            graph_seconds=build,
            positive=0,
            outcome="undetermined",
        )
        tick = time.perf_counter()
        q = ep if part == "route" else sc[1][[0, -1]]
        assert fringe11.classify(g, b, z, f, k, q) == "undetermined"
        seed, info = (
            wrapped(g, b, t[1:3], f, k, z)
            if part == "route"
            else chain(g, b, q, f, k, z)
        )
        rec.update(info, search_s=time.perf_counter() - tick, reason="no_proposal")
        if seed is not None:
            meta, trace, arr = improve(g, b, q, seed, S["proposal_spacing"])
            write(root / (uid + ".trace.csv"), trace)
            rec.update(
                proposal=len(seed),
                passes=len(trace),
                projected=int("c" in arr),
                reason=meta["status"],
            )
            if "c" not in arr:
                meta, moves, arr = correct(g, b, q, arr["failed"], False)
                write(root / (uid + ".contact.csv"), moves)
                rec.update(added=len(moves), reason=meta["status"])
            if "c" in arr:
                mode = "projection" if rec["projected"] else "exchange"
                if part == "window":
                    assert np.array_equal(arr["path"][[0, -1]], q)
                    curve, arr = times(g, sc, arr["path"])
                    write(root / (uid + ".laws.csv"), curve)
                    rec.update(reason=curve[-1]["reason"], scheme=curve[-1]["law"])
                    mode += "_" + curve[-1]["law"]
                if arr is not None:
                    extra = bundle(g, b, sc, ep, rec, "posterior", mode, root, arr)
                    assert extra["agreed"]
                    rec.update(extra, positive=1, reason="pass")
            else:
                from protocol import atomic
                import io

                buf = io.BytesIO()
                np.savez_compressed(buf, seed=seed, failed=arr["failed"], endpoints=q)
                failed = root / (uid + ".failed.npz")
                atomic(failed, buf.getvalue())
                rec.update(failed=failed.name, failed_sha=sha(failed))
        rec["elapsed"] = time.perf_counter() - tick
        write(ck, [rec])
        print(uid, part, f, rec["reason"], round(rec["elapsed"], 2), flush=True)
        saved += read(ck)
    return saved


def run(j):
    assert S["manifest"] == frozen()["tasks"]
    tasks = {key(x): x for x in read(ROOT / "evidence_1.csv") if x["status"] == "open"}
    bounds = {key(x): x for x in read(ROOT / f"bounds_{j}.csv")}
    for i in range(j):
        for r in read(DEST / f"proof_{i}.csv"):
            if int(r["positive"]):
                del tasks[key(r)]
    for uid, x in tasks.items():
        assert bounds[uid]["why"] == "undetermined"
        x["graph"] = bounds[uid]["digest"]
    jobs = [
        (t, v, j) for t, v in group(tasks.values(), "layout", "view", "name").items()
    ]
    parts = parallel(work, jobs, min(3, int(os.getenv("WORKERS", "2")))) if jobs else []
    result = [r for block in parts for r in block]
    assert len(result) == len(tasks) and set(map(key, result)) == tasks.keys()
    if not result:
        from protocol import atomic

        atomic(DEST / f"proof_{j}.csv", b"uid,part,positive\n")
    else:
        write(DEST / f"proof_{j}.csv", result)
    print("stage", j, Counter((r["part"], r["reason"]) for r in result), flush=True)


def book():
    rows = read(ROOT / "evidence_1.csv")
    typed = {key(r): r for r in rows}
    assert len(rows) == len(typed)
    for j in range(len(S["levels"])):
        trials = read(DEST / f"proof_{j}.csv")
        assert set(map(key, trials)) == {
            k for k, x in typed.items() if x["status"] == "open"
        }
        for x in trials:
            r = typed[key(x)]
            r["level_" + str(j)] = x["reason"]
            if x["positive"] == "1":
                assert x["agreed"] == "1" and x["outcome"] == "constructed"
                r.update(
                    status="constructed",
                    **{
                        k: x[k]
                        for k in [
                            "method",
                            "coef_sha",
                            "source",
                            "record",
                            "archive",
                            "saved_sha",
                        ]
                    },
                )
    write(DEST / "evidence.csv", rows)
    for part in ["route", "window"]:
        print(
            part,
            Counter(
                r["status"]
                for r in rows
                if r["part"] == part and r["front"] != "endpoint"
            ),
        )


def tests():
    register()
    b = partition("rect")[0]
    g = grid(np.ones((80, 105), dtype=bool))
    ep = np.array([[1.5, 1.4, 0.0], [3.0, 1.6, 0.0]])
    trials = []
    for i in range(12):
        q = np.vstack([ep[0], [2.2, 1.4, 0.13 * i], ep[1]])
        t = np.array([5.0, 6.0]) if i % 3 else np.array([0.01, 0.01])
        # check() only reads name, knots and durations from a source scene.
        logs, arr = times(g, ("rect", q, t, np.empty((0, 2))), q)
        assert (arr is not None) == (i % 3 != 0)
        trials.append(dict(i=i, passage=int(arr is not None), n=len(logs)))
    write(DEST / "time_tests.csv", trials)
    print("verified time controls", len(trials))


if __name__ == "__main__":
    for m in sys.argv[1:]:
        if m == "test":
            tests()
        elif m == "book":
            book()
        elif m in ("0", "1"):
            run(int(m))
        else:
            raise KeyError(m)
