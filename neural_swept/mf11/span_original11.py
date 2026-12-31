"""Diagnostic only. Search beyond the initial trajectory's cropped bounding box.
The extra locations describe an extent to the graph. The path verifier and
dynamics use only the original state, time and geometry.
"""

from within11 import *


def enlarged(s, q, g, extra):
    # In SparseLift::visit the interior input locations enter ONLY the AABB.
    # Preserve the two physical endpoints exactly.
    local = g.local(q[:, :2])
    xy = np.array([local.min(0) - extra, local.max(0) + extra])
    limits = np.c_[xy @ old.rot(g.origin[2]).T + g.origin[:2], np.zeros(2)]
    return np.vstack([q[0], limits, q[1:]])


def rerun():
    unknown = {
        r["uid"] for r in read(OUT / "within_summary.csv") if not int(r["original"])
    }
    results = []
    for job in old.spec():
        if not any(u.startswith(f"{job[0]}.{job[1]}.") for u in unknown):
            continue
        g, tasks = load(job)
        for m, sc in tasks:
            uid = key(m)
            if uid not in unknown:
                continue
            name, q, t, o = sc
            for sub, k, pad in [(2, 8, 18.0), (4, 16, 18.0), (8, 32, 12.0)]:
                s = Solid(partition(name)[0], g, gate=1)
                tic = now()
                code, p, stats = lookup(
                    s, enlarged(s, q, g, pad), sub, k, 1, True, 8000.0, limit=600000
                )
                row = dict(
                    uid=uid,
                    f=sub,
                    k=k,
                    expansion_m=pad,
                    status="limit" if code < 0 else "exhausted",
                    code=code,
                    ms=ms(tic),
                    queries=s.counts()["pairs"],
                    **stats,
                )
                if p is not None:
                    assert np.allclose(q[[0, -1]], p[[0, -1]])
                    row.update(examine(g, sc, p))
                    row["length"] = np.linalg.norm(
                        np.diff(p[:, :2], axis=0), axis=1
                    ).sum()
                    if row["status"] == "duration":
                        row["relaxed"] = examine(g, sc, p, False)["status"]
                    buf = io.BytesIO()
                    np.savez_compressed(buf, path=p)
                    atomic(OUT / "span" / f"{uid}_{sub}.npz", buf.getvalue())
                results.append(row)
                print(
                    uid,
                    sub,
                    round(row["ms"], 3),
                    row["status"],
                    row.get("rest_s"),
                    flush=True,
                )
                write(OUT / "span.csv", results)
    assert len(results) == 3 * len(unknown)


if __name__ == "__main__":
    rerun()
