"""Additional independent certificate of released polynomials. Offline only.

Binary64 input values are interpreted as exact. The caller must provide the
actual occupancy bitmap in its map-local order and a simple robot polygon.
The proof deliberately returns unresolved on numerical / work limits.
"""

import ctypes as ct
from protocol import *
import shapely as sh

P, I, D, L = ct.c_void_p, ct.c_int, ct.c_double, ct.c_int64
tube = os.getenv("MF11_TUBE", "isotropic")
if tube not in ("isotropic", "axial"):
    raise ValueError(tube)
root = OUT / ("dyadic" if tube == "isotropic" else "dyadic_axial")
module = OUT / ("dyadic11.so" if tube == "isotropic" else "axial11.so")
native = ct.CDLL(str(module)).dyadic11
native.argtypes = [P, I, I, D, I, P, P, I, P, P, I, L, P]
native.restype = I
status = {
    1: "ok",
    0: "clearance_unresolved",
    -1: "domain",
    -2: "velocity_unresolved",
    -3: "acceleration_unresolved",
    -4: "join_unresolved",
}


def arr(x):
    return np.ascontiguousarray(x, np.float64)


def verify(g, body, c, t, limit=500000):
    if g.a.dtype != np.bool_ or type(g.discs) not in (bool, np.bool_):
        raise ValueError("expected static boolean occupancy and explicit cell shape")
    occ = np.ascontiguousarray(g.a, np.uint8)
    c, t, o, b = map(arr, (c, t, g.origin, body))
    if (
        b.ndim != 2
        or b.shape[1] != 2
        or o.shape != (3,)
        or t.ndim != 1
        or c.shape != (len(t), 6, 3)
        or occ.ndim != 2
        or max(*occ.shape, len(t), len(b)) > 1000000
        or not all(np.isfinite(a).all() for a in [c, t, o, b])
        or not np.isfinite(g.r)
        or type(limit) != int
        or not 1 <= limit <= 100000000
    ):
        raise ValueError("bad input dimensions or values")
    if len(b) < 3 or not sh.Polygon(b).is_valid:
        raise ValueError("simple polygon required")
    v = np.zeros(7, np.int64)
    code = native(
        occ.ctypes.data,
        *occ.shape,
        float(g.r),
        int(g.discs),
        o.ctypes.data,
        b.ctypes.data,
        len(b),
        c.ctypes.data,
        t.ctypes.data,
        len(t),
        limit,
        v.ctypes.data,
    )
    result = dict(
        zip(
            (
                "intervals",
                "leaves",
                "pairs",
                "depth",
                "dynamic",
                "last_segment",
                "join_units",
            ),
            map(int, v),
        )
    )
    result.update(status=status[code], code=int(code))
    return result


def replay(split, tags):
    from clock11 import dataset

    pin()
    entries = {}
    for tag in tags:
        data = [r for r in read(OUT / (tag + ".csv")) if int(r["success"])]
        assert data and all(r["coef_sha"] for r in data)
        entries[tag] = group(data, "archive")
    allrows = []
    for i, g, items in dataset(split):
        label = f"accepted_{i}.npz"
        memo = {}
        grid_sha = hashlib.sha256(
            g.a.tobytes()
            + np.array([*g.a.shape, g.r, *g.origin, g.discs], dtype="<f8").tobytes()
        ).hexdigest()
        for tag, by_file in entries.items():
            runs = by_file.pop((label,), [])
            if not runs:
                continue
            stage = root / tag
            ck = stage / f"{i}.csv"
            full = OUT / tag / label
            fingerprint = sha(full)
            if ck.exists():
                part = read(ck)
                assert len(part) == len(runs) and [r["coef_sha"] for r in part] == [
                    r["coef_sha"] for r in runs
                ]
                assert all(
                    r["grid_sha"] == grid_sha
                    and r["archive_sha"] == fingerprint
                    and r["checker"] == sha(module)
                    for r in part
                )
                allrows += part
                continue
            part = []
            native_sha = sha(module)
            with np.load(full, allow_pickle=False) as archive:
                for r in runs:
                    key = r["record"]
                    c = archive[key + "_c"]
                    t = archive[key + "_t"]
                    digest = hashlib.sha256(c.tobytes() + t.tobytes()).hexdigest()
                    assert digest == r["coef_sha"] and c.dtype == t.dtype == np.float64
                    b = arr(partition(r["name"])[0])
                    body_sha = hashlib.sha256(b.tobytes()).hexdigest()
                    sig = (digest, body_sha)
                    reused = sig in memo
                    if not reused:
                        begin = time.perf_counter()
                        result = verify(
                            g, b, c, t, limit=(10000000 if tube == "axial" else 500000)
                        )
                        result["proof_ms"] = (time.perf_counter() - begin) * 1000
                        memo[sig] = result
                    row = {
                        k: r[k]
                        for k in (
                            "dataset",
                            "map",
                            "uid",
                            "name",
                            "method",
                            "coef_sha",
                            "archive",
                            "record",
                        )
                    }
                    row.update(
                        tag=tag,
                        checker=native_sha,
                        archive_sha=fingerprint,
                        body_sha=body_sha,
                        grid_sha=grid_sha,
                        reused=int(reused),
                        segments=len(t),
                        **memo[sig],
                    )
                    part.append(row)
                    if row["status"] != "ok":
                        print(
                            "REVIEW",
                            tag,
                            r["uid"],
                            r["method"],
                            row["status"],
                            row["last_segment"],
                            flush=True,
                        )
            write(ck, part)
            allrows += part
        if i % 40 == 0:
            print(split, i, len(allrows), flush=True)
    assert all(not by_file for by_file in entries.values())
    for (tag,) in group(allrows, "tag"):
        part = [r for r in allrows if r["tag"] == tag]
        assert len(part) == len(set((r["method"], r["uid"]) for r in part))
        write(root / f"{tag}.csv", part)
        print(
            tag, len(part), collections.Counter(r["status"] for r in part), flush=True
        )
    return allrows


def summary():
    runs = []
    for source in sorted(root.glob("*.csv")):
        runs += read(source)
    rows = []
    for (tag, m), part in group(runs, "tag", "method").items():
        good = sum(r["status"] == "ok" for r in part)
        rows.append(
            dict(
                tag=tag,
                method=m,
                ok=good,
                records=len(part),
                max_join=max(int(r["join_units"]) for r in part) / 2**40,
                max_depth=max(int(r["depth"]) for r in part),
                mean_intervals=np.mean([int(r["intervals"]) for r in part]),
                ms=np.mean([float(r["proof_ms"]) for r in part]),
            )
        )
    write(OUT / "tables" / (root.name + ".csv"), rows)
    unique = {(r["grid_sha"], r["body_sha"], r["coef_sha"]) for r in runs}
    print(
        "rows",
        len(runs),
        "distinct map-body-curves",
        len(unique),
        "status",
        collections.Counter(r["status"] for r in runs),
    )
    if not runs or any(r["status"] != "ok" for r in runs):
        raise RuntimeError("unresolved extra certificate requires investigation")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        replay(sys.argv[1], sys.argv[2:])
