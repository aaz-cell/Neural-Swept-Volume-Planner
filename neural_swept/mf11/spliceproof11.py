"""Reconstruct positive splices, retaining all failed seeds and numerical checks."""

from pathlib import Path
import json, sys, os, time, io
from collections import Counter
import numpy as np
from tether11 import root, inventory, name
from extension11 import inputs, bundle
from protocol import read, write, sha, group, OUT, atomic, parallel
from strand11 import improve, verified
from weave11 import correct
from lift11 import lift, restrict
from closure11 import check
from front11 import profile
from flow11 import limits

S = json.loads(Path(__file__).with_suffix(".json").read_text())
folder = OUT / "spliceproof"


def minimum(p):
    v, w, a, alpha = S["rates"]
    delta = np.abs(np.diff(p, axis=0))
    d = np.linalg.norm(delta[:, :2], axis=1)
    t = delta[:, 2]
    q = np.maximum.reduce(
        [
            1.875 * d / v,
            1.875 * t / w,
            np.sqrt(10 * d / (a * 3**0.5)),
            np.sqrt(10 * t / (alpha * 3**0.5)),
            np.full(len(t), 0.03),
        ]
    )
    return q * S["guard"]


def retime(p, t0):
    h = minimum(p)
    if h.sum() > t0.sum():
        return None
    h = h * t0.sum() / h.sum()
    c = np.zeros((len(h), 6, 3))
    c[:, 0] = p[:-1]
    c[:, 3:] = (np.array([10.0, -15.0, 6.0]) / h[:, None] ** np.arange(3, 6))[
        :, :, None
    ] * np.diff(p, axis=0)[:, None, :]
    return restrict(c, h, t0)


def test():
    rng = np.random.default_rng(S["seed"])
    rows = []
    from block import joints

    for n in range(2, 122):
        p = rng.normal(size=(n, 3))
        m = minimum(p)
        assert np.all(m > 0)
        t = rng.uniform(0.1, 1.0, 8)
        t = t * m.sum() * 1.1 / t.sum()
        assert retime(p, 0.5 * t) is None
        c, u = retime(p, t)
        j = joints(c, u)
        error = max(
            abs(j[1, 0, 0] - p[0]).max(),
            abs(j[0, -1, 0] - p[-1]).max(),
            abs(j[0, :-1] - j[1, 1:]).max(),
        )
        assert (
            abs(t.sum() - u.sum()) < 1e-9 and error < 1e-8 and min(limits(c, u)[0]) == 1
        )
        rows.append(dict(n=n, h=m.sum(), duration=t.sum(), error=error))
    write(folder / "test.csv", rows)
    print("retiming", len(rows), max(r["error"] for r in rows), flush=True)


def one(g, b, sc, ep, source, j):
    part = folder / str(j)
    label = name(source)
    cell = part / (label + ".csv")
    if cell.exists():
        return read(cell)[0]
    q = ep if source["part"] == "route" else sc[1][[0, -1]]
    trial = dict(
        uid=source["uid"],
        map=source["map"],
        name=source["name"],
        part=source["part"],
        level=j,
        outer=source["outer"],
        outcome=source["outer"],
        chain=source.get("chain"),
    )
    if source["proposal"]:
        path = root / str(j) / source["proposal"]
        assert source["hash"] == sha(path)
        with np.load(path, allow_pickle=False) as z:
            p = z["seed"]
            assert np.array_equal(z["endpoints"], q)
        if source["part"] == "window":
            assert np.array_equal(p[[0, -1]], q)
        tick = time.perf_counter()
        meta, log, arr = improve(g, b, q, p)
        write(part / (label + ".steps.csv"), log)
        trial.update(d0=log[0]["min"], d1=log[-1]["min"], stage=meta["status"])
        mode = "projection"
        if "c" not in arr:
            meta, follow, arr = correct(g, b, q, arr["failed"], False)
            write(part / (label + ".corrections.csv"), follow)
            mode = "exchange"
        reason = meta.get("status", "")
        if "c" in arr and source["part"] == "window":
            p = arr["path"]
            assert np.array_equal(p[[0, -1]], q)
            t0 = sc[2]
            trial.update(
                allocated=t0.sum(), duration0=arr["t"].sum(), minimum=minimum(p).sum()
            )
            pair = lift(p, t0)
            if pair is None:
                pair = retime(p, t0)
                mode += "_retimed"
            if pair is None:
                reason = "duration"
            else:
                c, t = pair
                ok, review = check(g, sc, c, t)
                if ok:
                    arr = dict(c=c, t=t, path=p)
                else:
                    reason = "verification"
        trial.update(seconds=time.perf_counter() - tick, reason=reason)
        if reason == "ok":
            # Different subdirectories avoid a collision between a local and a global certificate.
            trial.update(
                bundle(
                    g,
                    b,
                    sc,
                    ep,
                    trial,
                    "lift" + str(j),
                    mode,
                    part / source["part"],
                    arr,
                )
            )
        else:
            buf = io.BytesIO()
            np.savez_compressed(buf, **arr)
            dest = part / (label + ".failed.npz")
            atomic(dest, buf.getvalue())
            trial.update(failed=dest.name, failed_sha=sha(dest))
    write(cell, [trial])
    print(
        label,
        j,
        trial["outcome"],
        trial.get("reason", ""),
        trial.get("minimum", ""),
        flush=True,
    )
    return read(cell)[0]


def run(job):
    key, body, group0, j = job
    g, b, items = inputs(key, body)
    index = {m["uid"]: (sc, ep) for m, sc, t, ep in items}
    return [one(g, b, *index[x["uid"]], x, j) for x in group0]


def assess(j):
    records = {name(x): x for x in read(OUT / ("tether_" + str(j) + ".csv"))}
    relevant = [records[name(x)] for x in inventory() if x["outcome"] == "undetermined"]
    jobs = [(k, b, v, j) for (k, b), v in group(relevant, "map", "name").items()]
    rows = [
        x for p in parallel(run, jobs, min(4, int(os.getenv("WORKERS", 2)))) for x in p
    ]
    assert len(rows) == len(relevant)
    write(OUT / ("spliceproof_" + str(j) + ".csv"), rows)
    print(j, Counter((x["part"], x["outcome"]) for x in rows))


def combine():
    allrows = inventory()
    chart = {name(x): x for x in allrows}
    for j in [0, 1]:
        v = read(OUT / ("spliceproof_" + str(j) + ".csv"))
        for x in v:
            prev = chart[name(x)]
            z = x["outcome"]
            prev["lift" + str(j)] = z
            if z == "undetermined":
                continue
            if prev["outcome"] == "undetermined":
                hold = {k: prev[k] for k in ["front", "first", "last", "original"]}
                prev.update(x)
                prev.update(hold)
            if prev["outcome"] != z:
                raise AssertionError(("conflicting proof", prev, x))
    assert all(int(x["agreed"]) for x in allrows if x["outcome"] == "constructed")
    write(OUT / "spliceproof.csv", allrows)
    summary = []
    for k in ("window", "route"):
        v = [x for x in allrows if x["part"] == k and x["front"] != "endpoint"]
        for field in ("all", "map", "name"):
            for (z,), batch in (
                group(v, field).items() if field != "all" else [(("all",), v)]
            ):
                counts = Counter(x["outcome"] for x in batch)
                row = dict(
                    part=k,
                    field=field,
                    key=z,
                    n=len(batch),
                    **{
                        label: counts[label]
                        for label in [
                            "constructed",
                            "fixed",
                            "separated",
                            "undetermined",
                        ]
                    }
                )
                summary.append(row)
                if field == "all":
                    print(row)
    write(OUT / "tables" / "laserhold" / "refined.csv", summary)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "test":
            test()
        elif job == "book":
            combine()
        elif job.isdigit():
            assess(int(job))
        else:
            raise ValueError(job)
