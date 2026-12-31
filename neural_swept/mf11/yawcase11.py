"""The two post-diagnostic lifted-yaw cases. No credit to the online solver."""

import io, sys, time, json, hashlib
from pathlib import Path
import numpy as np
from bonn11 import stream, lock
from closure11 import check
from quick11 import lookup
from front11 import profile
from solid11 import Solid
from lift11 import lift
from protocol import OUT, pin, partition, read, write, atomic, sha

S = json.loads(Path(__file__).with_suffix(".json").read_text())
dest = OUT / "yawcase"


def study(g, m, sc, f, k, coupled, wrap=False):
    name, q, t, obs = sc
    base = q.copy()
    if wrap:
        q = q.copy()
        q[-1, 2] -= np.rint((q[-1, 2] - q[0, 2]) / (2 * np.pi)) * 2 * np.pi
        if abs(q[-1, 2] - base[-1, 2]) < 1.0e-7:
            return []
    uid = m["uid"]
    prefix = dest / f"{uid}_{f}_{k}_{coupled}_{int(wrap)}"
    index = Path(str(prefix) + ".csv")
    if index.exists():
        return read(index)
    source = hashlib.sha256(q.tobytes() + t.tobytes()).hexdigest()
    ts = time.perf_counter()
    region = Solid(partition(name)[0], g, gate=2)
    code, p, info = lookup(
        region, q, f, k, coupled, 1, S["watchdog"], limit=S["maximum"]
    )
    row = dict(
        uid=uid,
        source=source,
        wrap=int(wrap),
        yaw_requested=base[-1, 2] - base[0, 2],
        yaw_tested=q[-1, 2] - q[0, 2],
        initial_s=t.sum(),
        f=f,
        k=k,
        together=coupled,
        code=code,
        search_ms=(time.perf_counter() - ts) * 1000,
        queries=region.counts()["pairs"],
        **info,
        decision={0: "exhausted", -1: "timeout", -2: "resource", -3: "node cap"}.get(
            code, "found"
        ),
    )
    arrays = {}
    if p is not None:
        assert np.max(abs(q[[0, -1]] - p[[0, -1]])) < 1.0e-9
        arrays["path"] = p
        row["required_s"] = float(profile(p)[1].sum())
        proposed = lift(p, t)
        if proposed is None:
            row["decision"] = "duration"
        else:
            c, h = proposed
            valid, details = check(g, (name, q, t, obs), c, h)
            row.update(details)
            row["decision"] = "verified" if valid else "veto"
            if valid:
                arrays.update(c=c, t=h)
                row["hash"] = hashlib.sha256(c.tobytes() + h.tobytes()).hexdigest()
        compressed = io.BytesIO()
        np.savez_compressed(compressed, **arrays)
        path = Path(str(prefix) + ".npz")
        atomic(path, compressed.getvalue())
        row.update(archive=path.name, sha=sha(path))
    row["positive"] = int(not wrap and row["decision"] == "verified")
    write(index, [row])
    print(
        uid,
        f,
        k,
        coupled,
        wrap,
        code,
        row["decision"],
        row.get("required_s"),
        round(row["search_ms"], 2),
        flush=True,
    )
    return read(index)


def run():
    pin()
    assert lock()["tasks"] == S["inputs"]
    roster = set(S["names"])
    rows = []
    for i, g, cases in stream():
        for m, sc in cases:
            if m["uid"] not in roster:
                continue
            roster.remove(m["uid"])
            for f, k, j in S["specs"]:
                for mod in [False, True]:
                    rows += study(g, m, sc, f, k, j, mod)
    assert not roster
    write(OUT / "yawcase.csv", rows)
    replay()


def replay():
    pending = {}
    for row in read(OUT / "yawcase.csv"):
        if row["decision"] != "verified":
            continue
        pending.setdefault(row["uid"], []).append(row)
    result = []
    for i, g, cases in stream():
        for m, sc in cases:
            for row in pending.pop(m["uid"], []):
                key, q, t, obs = sc
                path = dest / row["archive"]
                assert sha(path) == row["sha"]
                with np.load(path, allow_pickle=False) as z:
                    c = z["c"]
                    h = z["t"]
                assert (
                    hashlib.sha256(c.tobytes() + h.tobytes()).hexdigest() == row["hash"]
                )
                if int(row["wrap"]):
                    q = q.copy()
                    q[-1, 2] -= np.rint((q[-1, 2] - q[0, 2]) / (2 * np.pi)) * 2 * np.pi
                assert (
                    hashlib.sha256(q.tobytes() + t.tobytes()).hexdigest()
                    == row["source"]
                )
                valid, details = check(g, (key, q, t, obs), c, h)
                assert valid and int(row["positive"]) == 1 - int(row["wrap"])
                result.append(
                    dict(
                        uid=m["uid"],
                        variant=row["archive"],
                        eligible=row["positive"],
                        **details,
                    )
                )
    assert not pending
    write(OUT / "tables" / "bonn" / "yaw_recheck.csv", result)
    print(
        "verified arcs",
        len(result),
        "eligible trajectories",
        sum(int(x["eligible"]) for x in result),
        flush=True,
    )


if __name__ == "__main__":
    if "replay" in sys.argv:
        replay()
    else:
        run()
