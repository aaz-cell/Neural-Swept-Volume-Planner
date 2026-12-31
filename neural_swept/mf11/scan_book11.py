"""Offline closure of *both* denominators on the two real map products.
One genuine positive witness or an exclusion reason for every row.
"""

from integer11 import *
from closure11 import check
from slam11 import real_jobs, real_map, prepare_real
from trial11 import shapes
from contextlib import ExitStack


def sources(names):
    d = {}
    for tag in names:
        verified = {
            (r["uid"], r["method"]): r
            for r in read(OUT / "dyadic_axial" / f"{tag}.csv")
        }
        for r in read(OUT / f"{tag}.csv"):
            if not int(r["success"]):
                continue
            audit = verified[r["uid"], r["method"]]
            assert audit["status"] == "ok" and audit["coef_sha"] == r["coef_sha"]
            assert float(r["audit_ms"]) > 0 and not int(r["wrong"])
            d.setdefault(r["uid"], (tag, r))
    return d


def replay():
    pin()
    shapes()
    outer = {r["uid"]: r for r in read(OUT / "fringe_8_512.csv")}
    local = sources(["flat_ros2", "range_diag_ros2", "flat_diag_ros2"])
    routes = sources(["traverse_ros2"])
    out = []
    for job in real_jobs():
        _, key, name, _ = job
        g, tasks = real_map(key)
        archives = {}
        with ExitStack() as context:
            for (m, sc), task in zip(prepare_real(job), tasks, strict=True):
                uid = m["uid"]
                assert m["id"] == task[0] and uid in outer
                for kind, index in [("route", routes), ("local", local)]:
                    if kind == "local" and sc is None:
                        continue
                    record = dict(
                        kind=kind,
                        map=key,
                        name=name,
                        uid=uid,
                        front=m["front"],
                        outcome=outer[uid][kind],
                    )
                    assert record["outcome"] in ("fixed", "separated", "undetermined")
                    if uid in index:
                        assert record["outcome"] == "undetermined"
                        tag, r = index.pop(uid)
                        filename = OUT / tag / r["archive"]
                        if filename not in archives:
                            archives[filename] = context.enter_context(
                                np.load(filename, allow_pickle=False)
                            )
                        z = archives[filename]
                        k = r["record"]
                        c, t = z[k + "_c"], z[k + "_t"]
                        digest = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        assert digest == r["coef_sha"]
                        record.update(
                            outcome="constructed",
                            source=tag,
                            method=r["method"],
                            archive=str(filename.relative_to(OUT)),
                            key=k,
                            coef_sha=digest,
                        )
                        if kind == "local":
                            good, info = check(g, sc, c, t)
                            assert good, (uid, info)
                            record.update(info)
                        else:
                            b = partition(name)[0]
                            ep = np.c_[g.world(np.asarray(task[1:3])), np.zeros(2)]
                            why, metrics = full_audit(g, b, c, t, ep)
                            assert why == "ok"
                            status, info = limits(c, t)
                            assert (status == 1).all()
                            why, lo, hi, count, other = threshold(g, b, c, t)
                            assert why == "ok" and lo >= SAFE
                            v = exact.verify(g, b, c, t, limit=10000000)
                            assert v["code"] == 1
                            record.update(
                                integer=v["status"],
                                independent=why,
                                independent_lower=lo,
                                ratio_bound=info[:, 1].max(),
                                duration=sum(t),
                                integer_pairs=v["pairs"],
                            )
                    out.append(record)
        print(key, name, len(out), flush=True)
    assert len(out) == 529 and not local and not routes
    write(OUT / "scan_book.csv", out)
    totals = []
    for kind in ("route", "local"):
        part = [r for r in out if r["kind"] == kind]
        for key, v in [("both", part)] + [
            (m[0], rows) for m, rows in group(part, "map").items()
        ]:
            counts = collections.Counter(r["outcome"] for r in v)
            totals.append(dict(kind=kind, map=key, n=len(v), **counts))
            print(totals[-1])
    write(OUT / "tables" / "scan_book.csv", totals)


if __name__ == "__main__":
    replay()
