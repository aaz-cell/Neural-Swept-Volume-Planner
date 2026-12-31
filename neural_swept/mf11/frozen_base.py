"""Instrument MF9/MF10 exactly as in MF10 public10.run, preserving workload."""

from protocol import *


def baseline(grid, sc, name, cap=35, k=8, limit=np.inf):
    row, c = legacy.repair(sc, name, cap, k, limit)
    row["point_ok"] = row["success"]
    row["area_ms"] = 0.0
    row["area_checks"] = 0
    if grid is not None:
        start = time.perf_counter()
        if c is not None:
            p = partition(sc[0])[0]
            w, lo, hi, n = certify(grid, p, c, sc[2])
            row.update(
                grid_lower=lo, grid_upper=hi, grid_calls=n, grid_reason=w, area_checks=1
            )
            if w != "ok":
                row.update(success=0, reason="grid_" + w)
        row["area_ms"] = (time.perf_counter() - start) * 1000.0
        row["ms"] += row["area_ms"]
        if row["ms"] > cap:
            row.update(success=0, reason="timeout", over=row["ms"] - cap)
        if row["success"]:
            start = time.perf_counter()
            try:
                old.audit_grid(grid, p, c, sc[2])
            except AssertionError:
                row.update(success=0, reason="audit_grid_reject", wrong=1)
            row["audit_ms"] += (time.perf_counter() - start) * 1000
    return row, c if row["success"] else None


def do(job):
    grid, data = load(job)
    out = []
    for m, sc in data:
        if sc is None:
            continue
        for key0 in np.random.default_rng(2511 + int(m["id"])).permutation(BASES):
            row, c = baseline(grid, sc, str(key0))
            out.append(
                dict(
                    uid=key(m),
                    dataset=m["dataset"],
                    map=m["map"],
                    method=str(key0),
                    **row,
                )
            )
    return out


def run(tag, smoke=False):
    cpu = pin()
    legacy.warm()
    legacy.pin()
    print("baseline, pinned", cpu, flush=True)
    jobs = list(old.spec())
    target = OUT / tag
    target.mkdir(parents=True, exist_ok=True)
    jobs = jobs if not smoke else [jobs[0], jobs[1], jobs[300], jobs[-1]]
    rows = []
    for i, job in enumerate(jobs):
        f = target / f"map_{i}.csv"
        if not f.exists():
            write(f, do(job))
        rows.extend(read(f))
        if i % 25 == 0 or i >= 300:
            print(i, len(rows), flush=True)
    write(OUT / (tag + ".csv"), rows)
    for m in BASES:
        v = [r for r in rows if r["method"] == m]
        print(
            m,
            len(v),
            sum(int(r["success"]) for r in v),
            np.mean([float(r["ms"]) for r in v]),
        )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[1] == "smoke_base")
