"""Post-confirmation mechanism check. Change the spatial search region only.

A finite path in this file is a witness after continuous verification.
A failed graph search has no converse. Never included in online scores.
"""

from collections import Counter
import hashlib
import io
import json
import numpy as np
from protocol import OUT, read, write, dump, atomic, sha, partition, pin
from retrospect11 import problems, folder
from quick11 import lookup, lift, profile, Solid, now, ms
from closure11 import check

settings = dict(
    phase=2,
    orientations=16,
    limit=150000,
    watchdog=120000,
    coincident_actions=True,
    feature="position domain only",
    domain=["initial-window box", "whole map"],
)


def corners(g, e):
    # sparse_lift11 uses the intermediate positions ONLY to bound the search.
    # A hint for its spatial domain; never fitted, never a waypoint constraint.
    pts = g.world(np.array([[0, 0], np.array(g.a.shape) - 1]))
    return np.vstack([e[0], np.c_[pts, [0.0, 0.0]], e[1]])


def trial(g, entry, endpoints, sc, wide, settings):
    name = entry["name"]
    tic = now()
    reference = sc[1] if entry["kind"] == "window" else endpoints
    bounds = corners(g, endpoints) if wide else reference
    assert np.array_equal(bounds[[0, -1]], endpoints)
    s = Solid(partition(name)[0], g, gate=1)
    code, path, cost = lookup(
        s,
        bounds,
        settings["phase"],
        settings["orientations"],
        True,
        1,
        settings["watchdog"],
        settings["limit"],
    )
    if code == -1:
        raise RuntimeError("diagnostic watchdog")
    result = dict(
        uid=entry["uid"],
        map=entry["map"],
        name=name,
        kind=entry["kind"],
        wide=int(wide),
        search_ms=ms(tic),
        pops=cost["extra_nodes"],
        edges=cost["extra_edges"],
        queries=s.counts()["pairs"],
        code=code,
        constructed=0,
        reason={-3: "node_limit", -2: "domain", 0: "front"}.get(code, "path"),
    )
    if path is None:
        return result
    assert np.max(abs(path[[0, -1]] - endpoints)) < 1e-10
    result.update(
        path_length=np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum(),
        exit_m=max(
            0.0,
            float(np.max(path[:, :2].max(0) - reference[:, :2].max(0))),
            float(np.max(reference[:, :2].min(0) - path[:, :2].min(0))),
        ),
    )
    c, t = profile(path)
    result["profile_time"] = t.sum()
    if entry["kind"] == "window":
        result["original_time"] = sc[2].sum()
        feasible = lift(path, sc[2])
        if feasible is None:
            result.update(reason="profile_time")
            return result
        c, t = feasible
        task = sc
    else:
        task = (name, endpoints, t, np.empty((0, 2)))
    ok, verification = check(g, task, c, t)
    result.update(verification)
    if not ok:
        result.update(reason="verification")
        return result
    output = folder / (
        "wide_"
        + hashlib.sha256(
            (entry["uid"] + entry["kind"] + str(wide)).encode()
        ).hexdigest()
        + ".npz"
    )
    data = io.BytesIO()
    np.savez_compressed(data, c=c, t=t, path=path)
    atomic(output, data.getvalue())
    with np.load(output, allow_pickle=False) as z:
        assert np.array_equal(c, z["c"]) and np.array_equal(t, z["t"])
    result.update(
        file=output.name,
        archive_sha=sha(output),
        constructed=1,
        reason="verified",
        hash=hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest(),
    )
    return result


def run():
    pin()
    records = []
    queue = {
        (r["uid"], r["kind"])
        for r in read(folder / "report.csv")
        if r["state"] == "unknown"
    }
    for i, g, items in problems():
        for v, e, sc in items:
            key = (v["uid"], v["kind"])
            if key not in queue:
                continue
            queue.remove(key)
            for wide in (False, True):
                trial_row = trial(g, v, e, sc, wide, settings)
                records.append(trial_row)
        print(i, len(records), flush=True)
    if queue:
        raise ValueError("missing cases")
    write(folder / "span.csv", records)
    dump(folder / "span.json", settings)
    print(Counter((r["kind"], r["wide"], r["reason"]) for r in records))


if __name__ == "__main__":
    run()
