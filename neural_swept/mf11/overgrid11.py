"""11.69. Retrospective bounds on fine raster tasks. Refusal evidence only."""

from outer_int11 import *
from slam11 import real_jobs, real_map, prepare_real, shapes
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import math

here = OUT / "rastbounds"
routines = ct.CDLL(str(OUT / "overgrid11.so"))
volume = routines.overgrid11
volume.argtypes = [P, I, P, I, I, D, I, I, P, I, P]
volume.restype = I


def build(g, b, f, k):
    b = arr(b)
    assert g.origin[2] == 0 and not g.discs and g.a.dtype == np.bool_
    assert sh.Polygon(b).is_valid
    if not interior(b, [0.0, 0.0]):
        # Auxiliary point in recess11's lower crossbar.
        assert interior(b, [0.0, -0.08001]) and Q(0.08001) < Q(9, 100)
    occ = np.ascontiguousarray(g.a, np.uint8)
    diag = np.zeros(2, np.int64)
    for cap in (500000, 5000000, 10000000):
        result = np.empty((cap, 5), np.int32)
        n = volume(
            b.ctypes.data,
            len(b),
            occ.ctypes.data,
            *g.a.shape,
            g.r,
            f,
            k,
            result.ctypes.data,
            cap,
            diag.ctypes.data,
        )
        if n != -2:
            break
    if n < 0:
        raise ValueError(("mask construction failed", f, k, n))
    return result[:n].copy(), diag


def at(runs, f, k, g, q):
    assert g.origin[2] == 0
    x, y = [math.floor((Q(r) - Q(o)) * f / Q(g.r)) for r, o in zip(q[:2], g.origin[:2])]
    yaw = Q(q[2])
    a = round(float(yaw) * k / (2 * np.pi))
    assert max(abs(yaw * unit * k - 4 * a * b) for b in (PI2, PI2 + 1)) <= 2 * PI2 + Q(
        unit * k, 10**8
    )
    row = runs[(runs[:, 0] == a % k) & (runs[:, 1] == y)]
    parts = row[(row[:, 2] <= x) & (row[:, 3] > x)]
    assert len(parts) <= 1
    return -1 if not len(parts) else int(parts[0, 4])


def compare(g, b, poses, f, k):
    live = [witness(g, b, q) for q in poses]
    if any(x is not None for x in live):
        return "fixed"
    a, d = [at(f, k[0], k[1], g, p) for p in poses]
    return "separated" if a != d or a < 0 else "undetermined"


def test():
    rng = np.random.default_rng(116901)
    shapes()
    pin()
    rows = []
    for j in range(42):
        dims = (23, 27)
        n = ["rect", "chisel11", "recess11", "L", "circle", "jackal"][j % 6]
        b = arr(partition(n)[0])
        profile = rng.uniform(size=dims) < rng.uniform(0, 0.055)
        pitch = [0.05, 0.08, 0.1][j % 3]
        g = Grid(profile, pitch, [*rng.normal(size=2), 0.0]).setup()
        f, k = 2, 64
        runs, meta = build(g, b, f, k)
        ids = np.full((k, dims[0] * f, dims[1] * f), -1, dtype=np.int32)
        for a, y, x, h, v in runs:
            assert np.all(ids[a, y, x:h] < 0)
            ids[a, y, x:h] = v
        fg = ids >= 0
        # Independent connected components and yaw-wrap union.
        lab, num = label(fg, structure=np.ones((3, 3, 3), int))
        src = []
        dst = []
        z = np.pad(lab[0], 1)
        for i in range(3):
            for l in range(3):
                p = z[i : i + fg.shape[1], l : l + fg.shape[2]]
                ix = (p > 0) & (lab[-1] > 0)
                src.extend(p[ix])
                dst.extend(lab[-1][ix])
        tabs = coo_matrix((np.ones(len(src)), (src, dst)), shape=(num + 1, num + 1))
        _, cl = connected_components(tabs, directed=False)
        key = np.c_[cl[lab[fg]], ids[fg]]
        assert (
            len(np.unique(key, axis=0))
            == len(np.unique(key[:, 0]))
            == len(np.unique(key[:, 1]))
        )
        p = rng.random((1200, 3)) * [g.r * dims[1], g.r * dims[0], 2 * np.pi] + g.origin
        good = g.distances(b, p) >= SAFE
        ii = ((p[:, :2] - g.origin[:2]) * f / g.r).astype(int)
        iw = np.rint(p[:, 2] * k / (2 * np.pi)).astype(int) % k
        retained = fg[iw, ii[:, 1], ii[:, 0]]
        assert retained[good].all()
        for q in p[good][:20]:
            assert at(runs, f, k, g, q) >= 0
        rows.append(
            dict(
                test=j,
                n=len(p),
                free=int(good.sum()),
                excluded=int((~retained).sum()),
                lost_free=int(sum(~retained & good)),
                runs=len(runs),
                margin=meta[0] / 2**26,
            )
        )
    write(OUT / "overgrid_tests.csv", rows)
    print(
        len(rows),
        "component partitions matched",
        sum(x["n"] for x in rows),
        "poses,",
        sum(x["free"] for x in rows),
        "safe retained",
    )


def run(f, k):
    shapes()
    pin()
    local_ok = {
        r["uid"] for r in read(OUT / "boundwindow_ros2.csv") if int(r["success"])
    }
    route_ok = {r["uid"] for r in read(OUT / "raster_full.csv") if int(r["success"])}
    assert local_ok and route_ok
    out = []
    for job in real_jobs():
        _, key, name, _ = job
        g, tasks = real_map(key)
        b = arr(partition(name)[0])
        stamp = hashlib.sha256(
            g.a.tobytes() + g.origin.tobytes() + b.tobytes() + arr([g.r]).tobytes()
        ).hexdigest()
        cache = here / f"{key}_{name}_{f}_{k}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                assert str(z["hash"]) == stamp
                runs = z["runs"]
                meta = z["meta"]
        else:
            runs, meta = build(g, b, f, k)
            buf = io.BytesIO()
            np.savez_compressed(buf, runs=runs, meta=meta, hash=stamp)
            atomic(cache, buf.getvalue())
        cases = []
        for (m, sc), task in zip(prepare_real(job), tasks, strict=True):
            assert task[0] == m["id"]
            u = m["uid"]
            poses = np.c_[g.world(np.asarray(task[1:3])), np.zeros(2)]
            why = compare(g, b, poses, runs, (f, k))
            row = dict(
                uid=u,
                map=key,
                name=name,
                front=m["front"],
                runs=len(runs),
                margin=meta[0] / 2**26,
                route=why,
                route_witness=int(u in route_ok),
            )
            assert why == "undetermined" or u not in route_ok, (u, why)
            if sc is not None:
                row.update(
                    local=compare(g, b, sc[1][[0, -1]], runs, (f, k)),
                    local_witness=int(u in local_ok),
                )
                assert row["local"] == "undetermined" or u not in local_ok, (u, row)
            cases.append(row)
        print(
            key,
            name,
            len(runs),
            collections.Counter(x["route"] for x in cases),
            collections.Counter(x.get("local", "") for x in cases),
            flush=True,
        )
        out += cases
    assert len(out) == 360 and {x["uid"] for x in out} >= local_ok | route_ok
    for w in ["route", "local"]:
        print(
            w,
            collections.Counter(x[w] for x in out if w in x),
            sum(x.get(w + "_witness", 0) for x in out),
        )
    write(OUT / f"overgrid_{f}_{k}.csv", out)


if __name__ == "__main__":
    for op in sys.argv[1:]:
        if op == "test":
            test()
        else:
            run(*map(int, op.split(":")))
