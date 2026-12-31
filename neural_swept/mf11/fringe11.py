"""11.73. Bound the fine-grid gap without approximating blocked matter as points."""

from overgrid11 import *
from time import perf_counter

interval = ct.CDLL(str(OUT / "fringe11.so")).fringe11
interval.argtypes = volume.argtypes
interval.restype = I


def sparse(g, b, f, k, cap):
    assert g.origin[2] == 0 and not g.discs and sh.Polygon(b).is_valid
    if not interior(b, [0.0, 0.0]):
        assert Q(0.08001) < Q(9, 100) and interior(b, [0.0, -0.08001])
    occ = np.ascontiguousarray(g.a, np.uint8)
    b = arr(b)
    diag = np.zeros(2, np.int64)
    z = np.empty((cap, 5), np.int32)
    n = interval(
        b.ctypes.data,
        len(b),
        occ.ctypes.data,
        *g.a.shape,
        g.r,
        f,
        k,
        z.ctypes.data,
        cap,
        diag.ctypes.data,
    )
    if n < 0:
        raise ValueError(("bad dimensions", n, f, k, cap))
    return z[:n], diag


def check():
    shapes()
    rng = np.random.default_rng(117301)
    result = []
    invalid = arr(partition("U")[0])
    assert not interior(invalid, [0.0, 0.0]) and not interior(invalid, [0.0, -0.08001])
    try:
        sparse(Grid(np.zeros((10, 10), bool), 0.05), invalid, 1, 64, 1000)
    except AssertionError:
        pass
    else:
        raise ValueError("invalid reference point accepted")
    for method in (build, lambda g, b, f, k: sparse(g, b, f, k, 1000)):
        try:
            method(Grid(np.zeros((10, 10), bool), 0.05), arr(partition("L")[0]), 1, 32)
        except ValueError:
            pass
        else:
            raise ValueError("degenerate clearance budget accepted")
    for i in range(84):
        name = ["rect", "chisel11", "recess11", "L", "hook", "circle", "jackal"][i % 7]
        b = arr(partition(name)[0])
        f = i % 4 + 1
        k = [64, 96, 128][i % 3]
        pitch = 0.05 if k == 64 else 0.065
        occ = rng.random((35, 42)) < rng.choice([0.0, 0.005, 0.01, 0.03, 0.2])
        g = Grid(occ, pitch).setup()
        ref, counts = build(g, b, f, k)
        sparse_grid, diag = sparse(g, b, f, k, 500000)
        assert np.array_equal(ref, sparse_grid) and np.array_equal(counts, diag), i
        result.append(dict(i=i, name=name, f=f, k=k, n=len(ref)))
    write(OUT / "fringe_tests.csv", result)
    print("identical run partitions", len(result), sum(x["n"] for x in result))


def classify(g, b, z, f, k, poses):
    if any(witness(g, b, q) is not None for q in poses):
        return "fixed"

    def component(q):
        x, y = [
            math.floor((Q(r) - Q(o)) * f / Q(g.r)) for r, o in zip(q[:2], g.origin[:2])
        ]
        yaw = Q(q[2])
        a = round(float(yaw) * k / (2 * np.pi))
        assert max(
            abs(yaw * unit * k - 4 * a * m) for m in (PI2, PI2 + 1)
        ) <= 2 * PI2 + Q(unit * k, 10**8)

        # Do not convert z[:,0] to a Python list or copy the whole volume.
        def find(key, j, left=0, right=len(z)):
            while left < right:
                mid = (left + right) // 2
                if z[mid, j] < key:
                    left = mid + 1
                else:
                    right = mid
            return left

        first, beyond = find(a % k, 0), find((a % k) + 1, 0)
        low = find(y, 1, first, beyond)
        end = find(y + 1, 1, first, beyond)
        for r in z[low:end]:
            if r[2] <= x < r[3]:
                return int(r[4])
        return -1

    u, v = map(component, poses)
    return "separated" if u < 0 or u != v else "undetermined"


def investigate(f, k):
    shapes()
    old = {r["uid"]: r for r in read(OUT / "overgrid_4_256.csv")}

    def verified(tags):
        return {
            r["uid"]
            for t in tags
            for r in read(OUT / (t + "_ros2.csv"))
            if int(r["success"])
        }

    local = verified(["runs", "cell", "cell_diag"])
    full = verified(["traverse"])
    output = []
    for job in real_jobs():
        _, key, name, _ = job
        g, tasks = real_map(key)
        b = arr(partition(name)[0])
        digest = hashlib.sha256(
            g.a.tobytes()
            + g.origin.tobytes()
            + b.tobytes()
            + arr([g.r, f, k]).tobytes()
        ).hexdigest()
        cache = OUT / "fringes" / f"{key}_{name}_{f}_{k}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                assert str(saved["hash"]) == digest
                z = saved["runs"]
                diag = saved["meta"]
                seconds = float(saved["sec"])
        else:
            start = perf_counter()
            z, diag = sparse(
                g,
                b,
                f,
                k,
                min(150000000, max(1000000, int(3.1 * f * k * g.a.shape[0] * 2))),
            )
            seconds = perf_counter() - start
            memory = io.BytesIO()
            np.savez_compressed(memory, runs=z, meta=diag, hash=digest, sec=seconds)
            atomic(cache, memory.getvalue())
        v = []
        for (m, sc), task in zip(prepare_real(job), tasks, strict=True):
            assert m["id"] == task[0]
            u = m["uid"]
            q = np.c_[g.world(np.asarray(task[1:3])), np.zeros(2)]
            mode = classify(g, b, z, f, k, q)
            row = dict(
                uid=u,
                name=name,
                map=key,
                margin=diag[0] / 2**26,
                runs=len(z),
                seconds=seconds,
                route=mode,
                route_witness=int(u in full),
                local_witness=int(u in local),
            )
            assert mode == "undetermined" or u not in full, (u, mode)
            if sc is not None:
                row["local"] = classify(g, b, z, f, k, sc[1][[0, -1]])
                assert row["local"] == "undetermined" or u not in local, (u, row)
            v.append(row)
            if (f, k) == (4, 256):
                assert all(
                    row.get(key, "") == old[u][key] for key in ("route", "local")
                )
        print(
            key,
            name,
            len(z),
            round(seconds, 4),
            *[
                collections.Counter(r[w] for r in v if w in r)
                for w in ["route", "local"]
            ],
        )
        output.extend(v)
        del z
    assert len(output) == len(old) == 360
    write(OUT / f"fringe_{f}_{k}.csv", output)
    for w in ("route", "local"):
        print(
            w,
            collections.Counter(r[w] for r in output if w in r),
            sum(r[w + "_witness"] for r in output),
        )


if __name__ == "__main__":
    pin()
    for job in sys.argv[1:]:
        if job == "test":
            check()
        else:
            investigate(*map(int, job.split(":")))
