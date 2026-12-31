"""Validation only. Compare the original GEOS implementation and grid scan
on the frozen collision windows and every archived hull-checked trajectory.
"""

from review11 import *


def check(part):
    cpu = pin()
    tag = "review_" + part
    keep = {
        r["uid"]
        for r in read(OUT / "frozen.csv")
        if r["front"] == "repair" and (part == "all" or r["dev"] == "1")
    }
    approved = group(
        [
            r
            for r in read(OUT / "dual_full.csv")
            if r["uid"] in keep and r["success"] == "1"
        ],
        "archive",
    )
    rows = []
    for i, j in enumerate(old.spec()):
        if part == "dev" and j[0] == "barn" and j[1] % 5 != 2:
            continue
        f = OUT / tag / f"{i}.csv"
        if not f.exists():
            g, pairs = load(j)
            subset = [
                (key(m), "input", coeff(sc[1], sc[2]), sc[2])
                for m, sc in pairs
                if key(m) in keep
            ]
            b = partition(j[2])[0]
            archive = f"accepted_{i}.npz"
            with np.load(OUT / "dual_full" / archive, allow_pickle=False) as z:
                for r in approved[archive,]:
                    c, t = z[r["record"] + "_c"], z[r["record"] + "_t"]
                    assert (
                        hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                        == r["coef_sha"]
                    )
                    subset.append((r["uid"], r["method"], c, t))
            records = []
            for u, k, c, t in subset:
                g0 = Review(g)
                row = dict(uid=u, method=k, dataset=j[0], map=j[1], cpu=cpu)
                for v, h in [("geos", g), ("scan", g0)]:
                    t0 = time.perf_counter()
                    w, l, r, n = certify(h, b, c, t)
                    if w == "ok":
                        old.audit_grid(h, b, c, t)
                    dt = (time.perf_counter() - t0) * 1000
                    row.update(
                        {
                            v + "_ms": dt,
                            v + "_status": w,
                            v + "_checks": n,
                            v + "_lower": l,
                            v + "_upper": r,
                        }
                    )
                row.update(poses=g0.n, pairs=g0.pairs, visited=g0.cells)
                records.append(row)
            write(f, records)
        if f.stat().st_size > 2:
            rows.extend(read(f))
        if i % 40 == 0 or i > 300:
            print(i, len(rows), flush=True)
    write(OUT / f"{tag}.csv", rows)
    print(
        "initial and accepted",
        len(rows),
        collections.Counter((r["geos_status"], r["scan_status"]) for r in rows),
    )
    for k in ["input", "accepted"]:
        selected = [r for r in rows if (k == "input") == (r["method"] == "input")]
        print(
            k,
            len(selected),
            *[
                np.mean([float(r[mode + "_ms"]) for r in selected])
                for mode in ["geos", "scan"]
            ],
        )
    assert not any(r["scan_status"] == "ok" and r["geos_status"] != "ok" for r in rows)


if __name__ == "__main__":
    check(sys.argv[1])
