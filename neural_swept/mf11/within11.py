"""Offline failure adjudication for real local endpoints, isolated from the scheduler.

Input = every failure of a named complete run which has neither a fixed endpoint
nor a negative certificate. An infeasible time law or exhausted finite graph
does not rule out a feasible path. Count only trajectories verified on the
original time axis. Record relaxed-duration witnesses separately.
"""

from quick11 import lookup
from lift11 import lift, profile
from residual11 import negative
from flow11 import limits
from repair11 import now, ms, audit, dynamic_ok, metrics
from solid11 import Solid
from protocol import *
from threshold11 import threshold

VARIANTS = [(2, 8, 0), (4, 16, 1), (8, 32, 1), (8, 64, 1)]


def examine(g, sc, p, retime=True):
    name, q, t, o = sc
    body = partition(name)[0]
    raw, t1 = profile(p)
    answer = {"original_s": float(t.sum()), "rest_s": float(t1.sum()), "arcs": len(t1)}
    if retime:
        pair = lift(p, t)
        if pair is None:
            return dict(answer, status="duration")
    else:
        pair = (raw, t1)
    c, w = pair
    s = Solid(body, g, gate=1)
    val = s.check(c, w)
    if val[0] != 1:
        return dict(answer, status="witness" if val[0] == 0 else "unresolved")
    if not (limits(c, w)[0] == 1).all() or not dynamic_ok(metrics(c, w)):
        return dict(answer, status="dynamic")
    status, info = audit(g, (name, q, w, o), c)
    if status != "ok":
        return dict(answer, status="audit_" + status)
    v = threshold(g, body, c, w)
    if v[0] != "ok":
        return dict(answer, status="recheck_" + v[0])
    return dict(
        answer,
        status="proved",
        minimum_lower=info["lower"],
        derivatives=info["dynamic"],
    )


def probe(tag="local_original"):
    exc = negative(True)
    s0 = {
        r["uid"]: r
        for r in read(OUT / (tag + ".csv"))
        if r["method"] == "screen" and not int(r["success"]) and r["uid"] not in exc
    }
    results = []
    for j in old.spec():
        if not any(i.startswith(f"{j[0]}.{j[1]}.") for i in s0):
            continue
        g, tasks = load(j)
        for m, sc in tasks:
            uid = key(m)
            if uid not in s0:
                continue
            f = OUT / "within" / f"{uid}.csv"
            z = f.with_suffix(".npz")
            if not f.exists() or not z.exists():
                rows = []
                name, q, t, o = sc
                proposed = {}
                for sub, k, mix in VARIANTS:
                    tic = now()
                    s = Solid(partition(name)[0], g, gate=1)
                    code, p, counts = lookup(
                        s, q, sub, k, mix, True, 2500.0, limit=350000
                    )
                    row = dict(
                        uid=uid,
                        map=j[1],
                        name=name,
                        dataset=j[0],
                        reason=s0[uid]["reason"],
                        resolution=sub,
                        yaw=k,
                        mix=mix,
                        found=code,
                        search_ms=ms(tic),
                        queries=s.counts()["pairs"],
                        **counts,
                    )
                    if p is not None:
                        proposed[f"path_{sub}_{k}"] = p
                        row.update(examine(g, sc, p))
                        if row["status"] == "duration":
                            row["longer_time_only"] = examine(g, sc, p, False)["status"]
                        if row["status"] == "proved":
                            assert row["minimum_lower"] >= 0.09
                    else:
                        row.update(
                            status={
                                -3: "node_limit",
                                -2: "extent",
                                0: "exhausted",
                                -1: "timeout",
                            }[code]
                        )
                    row["total_ms"] = ms(tic)
                    rows.append(row)
                    print(
                        uid,
                        sub,
                        k,
                        row["status"],
                        round(row["search_ms"], 2),
                        flush=True,
                    )
                buf = io.BytesIO()
                np.savez_compressed(buf, **proposed)
                atomic(z, buf.getvalue())
                write(f, rows)
            results += read(f)
    assert len(results) == len(VARIANTS) * len(s0)
    write(OUT / "within.csv", results)
    v = group(results, "uid")
    report = []
    for (uid,), rows in v.items():
        proven = [r for r in rows if r["status"] == "proved"]
        relaxed = [r for r in rows if r.get("longer_time_only") == "proved"]
        report.append(
            dict(
                uid=uid,
                name=rows[0]["name"],
                dataset=rows[0]["dataset"],
                map=rows[0]["map"],
                votes=len(proven),
                original=int(bool(proven)),
                relaxed_only=int(bool(relaxed and not proven)),
                min_search_ms=min(
                    (float(r["search_ms"]) for r in proven), default=None
                ),
            )
        )
    print(collections.Counter((r["original"], r["relaxed_only"]) for r in report))
    write(OUT / "within_summary.csv", report)


if __name__ == "__main__":
    probe()
